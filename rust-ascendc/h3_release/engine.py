"""In-process control plane. Native and Python paths share the same tensor operations."""
import ctypes as c
from copy import copy
from functools import lru_cache
import os
from pathlib import Path
import time

_PHASES = ("text", "h3", "audio", "ltx")
_Callback = c.CFUNCTYPE(c.c_int, c.c_uint32, c.c_uint32)
_Batch = c.CFUNCTYPE(c.c_int, c.c_uint32, c.c_uint32, c.c_void_p)
_TASKS = ("h3", "audio", "map", "refine", "encode", "probe", "verify", "publish")


@lru_cache(maxsize=2)
def _load(path):
    lib = c.CDLL(path)
    try:
        lib.h3_pipeline_v1.argtypes = [c.c_uint32, _Callback]
        lib.h3_sample_v1.argtypes = [c.c_uint32, c.c_uint32, _Callback]
        lib.h3_resident_v1.argtypes = [c.POINTER(c.c_uint64), c.c_uint32, c.c_uint64]
        if hasattr(lib, "h3_queue_open"):
            lib.h3_queue_open.argtypes = [c.c_int, c.c_int, c.POINTER(c.c_void_p)]
            lib.h3_queue_close.argtypes = [c.c_void_p]
            lib.h3_queue_request.argtypes = [c.c_void_p, _Callback]
            lib.h3_queue_blocks.argtypes = [c.c_void_p, c.c_uint32, c.c_uint32, _Callback]
            if hasattr(lib, "h3_queue_pipeline"):
                lib.h3_queue_pipeline.argtypes = [c.c_void_p, c.c_int, c.c_uint32, _Batch]
    except AttributeError as error:
        raise ValueError(f"Incompatible H3 Rust engine: {path}") from error
    return lib


def _dispatch(function, *args, callback):
    # ctypes normally prints and drops exceptions in callbacks. Stop Rust before
    # the next operation and re-raise the original exception, including interrupts.
    failure = None

    @_Callback
    def invoke(op, index):
        nonlocal failure
        try:
            callback(op, index)
            return 0
        except BaseException as error:
            failure = error
            return 1

    status = function(*args, invoke)
    if failure is not None:
        raise failure
    if status:
        raise ValueError(f"Native H3 schedule rejected: {function.__name__}{args} ({status})")


class NpuQueue:
    """The model stays on its original devices. Only operation IDs cross the ABI."""

    def __init__(self, lib, first, second):
        self.lib = lib
        self.handle = c.c_void_p()
        h3, ltx = (d.index if d is not None else -1 for d in (first, second))
        if lib.h3_queue_open(h3, ltx, c.byref(self.handle)) or not self.handle:
            raise RuntimeError("Failed to acquire torch_npu streams")

    def close(self):
        if self.handle:
            status = self.lib.h3_queue_close(self.handle)
            self.handle = None
            if status:
                raise RuntimeError(f"Closing Rust NPU queue failed: {status}")

    def blocks(self, stage, count, run):
        def execute(_stage, index):
            run(index)
            self.counts[stage] += 1

        _dispatch(self.lib.h3_queue_blocks, self.handle, ("h3", "ltx").index(stage), count, callback=execute)

    def request(self, phases):
        self.counts = {"h3": 0, "ltx": 0}
        _dispatch(self.lib.h3_queue_request, self.handle, callback=lambda phase, _: phases[phase]())
        return {"runtime": "torch_npu", "streams": 3, "blocks": self.counts}


class Engine:
    def __init__(self, name="auto", resident_mib=0, *, resident_npu=False):
        if name not in ("auto", "python", "rust"):
            raise ValueError(f"Unknown engine: {name}")
        custom = os.environ.get("H3_RUST_LIBRARY")
        path = Path(custom).expanduser() if custom else Path(__file__).with_name("libh3_engine.so")
        # Loading libtorch_npu before import torch_npu registers the backend
        # twice. Only the initialized resident worker can open this variant.
        if resident_npu and not custom and path.with_name("libh3_engine_npu.so").is_file():
            path = path.with_name("libh3_engine_npu.so")
        if name == "auto":
            name = "rust" if custom or path.is_file() else "python"
        self.name = name
        self.lib = _load(str(path.resolve())) if name == "rust" else None
        if not 0 <= resident_mib < 2**44 or (resident_mib and not self.lib):
            raise ValueError("--resident-mib requires Rust and a non-negative weight budget")
        self.resident_mib = resident_mib
        self.placement = {}
        self.npu_queue = None

    def open_resident(self, stack, first, second):
        if self.lib and hasattr(self.lib, "h3_queue_open"):
            self.npu_queue = NpuQueue(self.lib, first, second)
            stack.callback(self.npu_queue.close)

    def request(self, generate, audio, refine):
        phases = (generate, audio, refine)
        if self.npu_queue is not None:
            return self.npu_queue.request(phases)
        for phase in phases:
            phase()
        return None

    def pipeline(self, first, jobs):
        """Rust joins the producer and media workers before any callback is released."""
        queue = self.npu_queue
        if queue is None or not hasattr(self.lib, "h3_queue_pipeline"):
            raise RuntimeError("Rebuild the resident Rust engine with --npu for --pipeline")
        errors = []

        @_Batch
        def dispatch(op, index, borrowed):
            local = None
            try:
                job = jobs[index]
                if borrowed:
                    # Nested block callbacks must use the calling thread's own
                    # queue. Never publish a borrowed handle to another worker.
                    local = copy(self)
                    local.npu_queue = copy(queue)
                    local.npu_queue.handle = borrowed
                    local.npu_queue.counts = job.counts
                job.execute(_TASKS[op], local)
                return 0
            except BaseException as error:
                errors.append(error)
                return 1
            finally:
                if local is not None:
                    local.npu_queue.handle = None

        try:
            stage_device = -1 if first is None else first.index
            status = self.lib.h3_queue_pipeline(queue.handle, stage_device, len(jobs), dispatch)
            if errors:
                raise errors[0]
            if status:
                raise RuntimeError(f"Rust pipeline failed: {status}")
        finally:
            for job in jobs:
                job.cleanup()

    def run(self, devices, launch):
        timings = {}

        def worker(index, ranks):
            phase = _PHASES[index]
            start = time.monotonic()
            launch(phase, ranks)
            timings[phase] = time.monotonic() - start

        if self.lib:
            _dispatch(self.lib.h3_pipeline_v1, devices, callback=worker)
        else:
            for i, phase in enumerate(_PHASES):
                worker(i, devices if phase in ("h3", "ltx") else 1)
        return timings

    def sample(self, stage, steps, predict, update):
        # Hold at most one prediction. Release it before starting the next step.
        if stage not in ("h3", "ltx"):
            raise ValueError(f"Unknown sampler: {stage}")
        if not self.lib:
            for i in range(steps):
                update(i, predict(i), stage == "ltx" and i == 0)
            return
        pending = None

        def execute(op, i):
            nonlocal pending
            if op == 0:
                pending = predict(i)
            else:
                update(i, pending, op == 2)
                pending = None

        _dispatch(self.lib.h3_sample_v1, int(stage == "ltx"), steps, callback=execute)

    def place_blocks(self, blocks, device):
        """Opt-in cache of immutable blocks, leaving CPU master copies for the rest."""
        if not self.resident_mib:
            return False
        from accelerate import cpu_offload

        sizes = [sum(t.numel() * t.element_size() for t in block.state_dict().values()) for block in blocks]
        count = self.lib.h3_resident_v1((c.c_uint64 * len(sizes))(*sizes), len(sizes), self.resident_mib << 20)
        if not 0 <= count <= len(blocks):
            raise RuntimeError("Invalid Rust block placement")
        for i, block in enumerate(blocks):
            if i < count:
                block.to(device)
            else:
                cpu_offload(block, execution_device=device, offload_buffers=True,
                            preload_module_classes=[type(block).__name__])
        self.placement = {"resident_blocks": count, "resident_bytes": sum(sizes[:count]),
                          "streamed_blocks": len(blocks) - count}
        return True

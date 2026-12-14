"""Warm the released half H3 and LTX models, never the generated features."""
import argparse
from copy import copy
from contextlib import ExitStack, nullcontext
import json
import os
from pathlib import Path
import statistics
import time

import torch

from .assets import read_assets, sha256
from .conditioning import prepare_h3_text
from .engine import Engine
from .h3_audio import decode_audio, load_audio_decoder
from .ltx_text import prepare_ltx_text
from .npu_backend import install_vsa, prepare_h3
from .profiles import validate_route
from .runtime import accelerator, save_tensors, synchronize, write_json
from .stage1 import PackedRequest, initial_states, noise_schedule, sample
from .stage1_weights import load_stage1_transformer
from .stage2 import map_saved_video, refine


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("assets", "prompt-file", "h3-text-cache", "ltx-text-cache", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--split-stages", action="store_true", help="Place H3 and LTX on separate NPUs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--warmups", type=int, default=2)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--engines", nargs="+", choices=("python", "rust"), default=["python", "rust"])
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--pipeline", action="store_true", help="Compare serial, isolated and pipelined Rust dispatch")
    mode.add_argument("--pipeline-only", action="store_true", help="Run the pipeline after serial model warmup")
    p.add_argument("--shared-process", action="store_true", help="Run both pipeline stages in one Torch host")
    ops = p.add_mutually_exclusive_group()
    ops.add_argument("--bf16-ops", action="store_true", help="Use exact 910B3 BF16 kernels for Rust inference")
    ops.add_argument("--compare-bf16", action="store_true", help="Compare both Rust pipelines on matching seeds")
    p.add_argument("--seed-stride", type=int, default=0, help="Increment seed between measured requests")
    args = p.parse_args()
    if args.shared_process and not (args.pipeline or args.pipeline_only):
        p.error("--shared-process requires a pipeline")
    if args.pipeline_only:
        args.engines = ["rust"]
    if args.compare_bf16 and not args.pipeline_only:
        p.error("--compare-bf16 requires --pipeline-only")
    if args.bf16_ops and ("rust" not in args.engines or not args.split_stages):
        p.error("--bf16-ops requires --split-stages and the rust engine")
    if (args.pipeline or args.pipeline_only) and (not args.split_stages or "rust" not in args.engines or args.warmups < 1):
        p.error("--pipeline needs --split-stages, the rust engine and at least one serial warmup")
    if args.seed_stride < 0 or args.seed + (args.runs - 1) * args.seed_stride >= 2**63:
        p.error("Invalid seed range")
    if args.warmups < 0 or args.runs < 1 or not 0 <= args.seed < 2**63:
        p.error("Invalid run counts or seed")
    if len(set(args.engines)) != len(args.engines):
        p.error("Specify each scheduler once")
    return args


def benchmark(args, device, prepared=None, assembly_s=0.0, *, peer=None):
    with ExitStack() as stack:
        return _benchmark(args, device, prepared, assembly_s, stack, peer)


def _benchmark(args, device, prepared, assembly_s, stack, peer):
    start = time.perf_counter()
    profile, geom = validate_route("half", "npu", 1, 124)
    serving = (args.pipeline or args.pipeline_only) and not args.shared_process and peer is None
    second = torch.device("npu", 1) if args.split_stages and peer is None else device
    if torch.npu.device_count() <= second.index:
        raise ValueError("Not enough visible devices for the selected placement")
    engines = [Engine(name, resident_npu=True) for name in args.engines]
    if args.bf16_ops or args.compare_bf16:
        from .bf16_ops import Operators, load
        load()
    for engine in engines:
        engine.open_resident(stack, None if peer else device, None if serving else second)
        if args.bf16_ops and engine.name == "rust" and engine.npu_queue is None:
            raise RuntimeError("BF16 dispatch needs the Rust NPU queue")
        if (args.pipeline or args.pipeline_only) and engine.name == "rust" and (
            engine.npu_queue is None or not hasattr(engine.lib, "h3_queue_pipeline")
        ):
            raise RuntimeError("Rebuild the resident engine with --npu before running the pipeline")
    # Fix weight placement across both schedulers. On one device leave room for
    # two sets of shared layers, temporary VAE activations and the active block.
    h3_policy = Engine("rust", 0 if args.split_stages else 17408, resident_npu=True)
    fine = {"placement": Engine("rust", 49152 if args.split_stages else 17408, resident_npu=True)}
    out = args.output
    assets, _ = read_assets(args.assets)
    if peer is None:
        out.mkdir(parents=True, exist_ok=False)
        prompt = args.prompt_file.read_text(encoding="utf-8").rstrip("\n")
        prepare_h3_text(prompt, assets, args.h3_text_cache, out / "h3_text.pt")
        prepare_ltx_text(assets, args.ltx_text_cache, out / "ltx_text.pt", "cpu")
        packet = torch.load(out / "h3_text.pt", map_location="cpu", weights_only=True)
        request = PackedRequest(packet, geom.video_shape(profile), geom.h3_audio, device)
        v_grid, a_grid = noise_schedule(profile, device)
        initial = initial_states(profile, geom, args.seed, device)
        templates = [request.inputs(*initial, v_grid[i], a_grid[i]) for i in range(profile.steps)]
        for entry in templates:
            del entry["hidden_states"], entry["audio_hidden_states"]
        del initial
        model, receipt = prepared if prepared is not None else load_stage1_transformer(profile, assets)
        audit = install_vsa(model, geom.input_frames, request.grid, request.prefix, device, 1,
                            package_root=assets["vsa_v3"])
        state = prepare_h3(model, device, templates, 1, quantize=False, precompute_adaln=True,
                           resident_bf16=args.split_stages, engine=h3_policy)
        audio_decoder = load_audio_decoder(assets["h3_audio_vae"], device)
        synchronize(device)
        setup = dict(prompt=prompt, seed=args.seed, profile="half", input_frames=124,
                     physical=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"), split_stages=args.split_stages,
                     placement=state.evidence(), block_cache=h3_policy.placement, route=audit.route,
                     weights=receipt, h3_setup_s=assembly_s + time.perf_counter() - start)
        write_json(out / "setup.json", setup)
        print("READY", setup["h3_setup_s"], setup["placement"], h3_policy.placement, flush=True)

    class Job:
        """One freshly sampled clip. Only its own stages can see its outputs."""

        def __init__(self, name, iteration, warmup, seed):
            self.run = out / f"{name}-{iteration:02d}"
            if not serving:
                self.run.mkdir()
            self.name, self.iteration, self.warmup, self.seed = name, iteration, warmup, seed
            self.latent = self.run / "h3_latents.pt"
            self.sound = self.run / "h3_audio.pt"
            self.stats, self.trace = {}, {}
            self.counts = {"h3": 0, "ltx": 0}
            self.audio = self.clean = self.media = None
            enabled = (args.bf16_ops and name != "python") or (args.compare_bf16 and name.startswith("bf16-"))
            self.ops = Operators() if enabled else None

        def operator_engine(self, engine):
            if self.ops is None:
                return engine
            scoped = copy(engine)
            scoped.bf16_ops = self.ops
            return scoped

        def generate(self, engine):
            if peer:
                peer.send(op="generate", name=self.name, iteration=self.iteration, seed=self.seed,
                          warmup=self.warmup, engine="rust" if self.name != "python" else "python")
                info = peer.read("latent", self.run.name)
                self.timings = info["timings"]
                self.h3_done = info["h3_done"]
                if engine.npu_queue is not None:
                    engine.npu_queue.counts["h3"] = info["blocks"]
                if self.ops:
                    self.ops.calls.update(info["ops"])
                return
            before = audit.snapshot()
            previous = state.completed_steps
            video, audio = initial_states(profile, geom, self.seed, device)
            video, self.audio, self.timings = sample(profile, geom, model, state, request, video,
                audio, v_grid, a_grid, self.operator_engine(engine), device, templates=templates)
            synchronize(device)
            self.h3_done = time.perf_counter()
            if audit.snapshot() != tuple(x + 4 for x in before) or state.completed_steps != previous + 4:
                raise RuntimeError("H3 did not execute four complete VSA forwards")
            # Publish the original latent packet before branching to audio and LBH.
            save_tensors(self.latent, {"video": video.cpu(), "audio": self.audio.cpu()})

        def decode(self):
            if peer:
                self.audio_done = peer.read("audio", self.run.name)["audio_done"]
                return
            waveform = decode_audio(audio_decoder, self.audio, geom, device)
            save_tensors(self.sound, {"audio": waveform})
            self.audio = None
            synchronize(device)
            self.audio_done = time.perf_counter()

        def finish(self, engine, deferred=False):
            self.media = refine(profile, geom, assets, self.latent, self.sound, out / "ltx_text.pt",
                                self.run, self.seed, second, 0, 1, engine=self.operator_engine(engine), cache=fine,
                                stats=self.stats, mapped=self.clean, defer_media=deferred)
            self.clean = None
            synchronize(second)

        def execute(self, op, engine):
            # ctypes callbacks from Rust workers do not inherit PyTorch's
            # device and inference-mode TLS. Select them for every callback.
            started = time.perf_counter()
            with torch.inference_mode():
                if op in ("h3", "audio"):
                    with nullcontext() if peer else torch.npu.device(device):
                        if op == "h3":
                            self.begin = started
                            self.generate(engine)
                        else:
                            self.decode()
                elif op in ("map", "refine"):
                    with torch.npu.device(second):
                        if op == "map":
                            self.clean = map_saved_video(profile, geom, assets, self.latent,
                                                         second, fine, self.stats)
                        else:
                            self.finish(engine, deferred=True)
                else:
                    getattr(self.media, op)()
            end = time.perf_counter()
            self.trace[op] = (started, end)
            if op == "publish":
                self.end = end

        def cleanup(self):
            if self.media is not None:
                self.media.cleanup()
            self.media = self.audio = self.clean = None

        def record(self, schedule, origin=None):
            result = json.loads((self.run / "stage2.json").read_text())
            row = dict(engine=self.name, iteration=self.iteration, warmup=self.warmup, seed=self.seed,
                       h3_s=self.h3_done - self.begin, h3_steps=self.timings,
                       audio_and_transfer_s=self.audio_done - self.h3_done, total_s=self.end - self.begin,
                       video_sha256=result["video_sha256"], latent_sha256=sha256(self.latent),
                       audio_sha256=sha256(self.sound), **self.stats)
            if schedule:
                row["npu_queue"] = schedule
            if self.ops:
                row["bf16_ops"] = dict(self.ops.calls)
                expected = dict(h3_mod=400, h3_gate=400, h3_rope=200, h3_swiglu=200,
                                ltx_qk_rope=144, ltx_cross_rope=288, ltx_mod=576,
                                ltx_gate=144, ltx_lora_add=1731)
                if self.ops.calls != expected:
                    raise RuntimeError(f"Incomplete BF16 half-124 dispatch: {self.ops.calls}")
            if origin is not None:
                row["timeline"] = {op: [start-origin, end-origin] for op, (start, end) in self.trace.items()}
            write_json(self.run / "timing.json", row)
            print("REQUEST", json.dumps(row), flush=True)
            rows.append(row)
            return row

    if serving:
        from .stage_worker import serve
        policies = {e.name: e for e in engines}

        def coarse(channel, command):
            policy = policies[command["engine"]]
            name = command["name"]
            if name not in {"rust", "python", "pipeline", "pipe-warmup", "isolated",
                            "bf16-warmup", "bf16-pipeline", "bf16-isolated"}:
                raise ValueError("Unexpected output group")
            job = Job(name, int(command["iteration"]), command["warmup"], command["seed"])

            def video():
                job.generate(policy)
                queue = policy.npu_queue
                channel.send(op="latent", job=job.run.name, timings=job.timings, h3_done=job.h3_done,
                             ops=dict(job.ops.calls) if job.ops else {},
                             blocks=queue.counts["h3"] if queue else 0)

            policy.request(video, job.decode, lambda: None)
            channel.send(op="audio", job=job.run.name, audio_done=job.audio_done)

        return serve(args, coarse, audit.verify)

    rows = []

    def seed_for(i):
        return args.seed + max(0, i - args.warmups) * args.seed_stride

    def serial(engine, i):
        job = Job(engine.name, i, i < args.warmups, seed_for(i))

        def finish():
            with torch.npu.device(second):
                job.finish(engine)

        synchronize(device)
        job.begin = time.perf_counter()
        schedule = engine.request(lambda: job.generate(engine), job.decode, finish)
        job.end = time.perf_counter()
        return job.record(schedule)

    for iteration in range(args.warmups + (0 if args.pipeline_only else args.runs)):
        for engine in (engines if iteration % 2 == 0 else reversed(engines)):
            serial(engine, iteration)

    medians = {}
    for engine in engines:
        chosen = [r for r in rows if r["engine"] == engine.name and not r["warmup"]]
        if chosen:
            medians[engine.name] = {k: statistics.median(r[k] for r in chosen) for k in chosen[0] if k.endswith("_s")}
    summary = dict(median_seconds=medians, warmups=args.warmups, runs=args.runs, rows=rows)
    if args.pipeline or args.pipeline_only:
        engine = next(e for e in engines if e.name == "rust")
        reference = [r for r in rows if r["engine"] == "rust" and not r["warmup"]]
        original = [r for r in rows if r["engine"] == "python" and not r["warmup"]]
        summary["pipeline_hosts"] = 2 if peer else 1

        def batch(name, start, size, warmup=False, paired=None):
            jobs = [Job(name, i, warmup, seed_for(i + args.warmups)) for i in range(start, start+size)]
            if not peer:
                synchronize(device)
            synchronize(second)
            begin = time.perf_counter()
            engine.pipeline(None if peer else device, jobs)
            wall = time.perf_counter() - begin
            completed = [job.end - begin for job in jobs]
            for job in jobs:
                if job.counts != {"h3": 200, "ltx": 144}:
                    raise RuntimeError(f"Incomplete Rust dispatch: {job.counts}")
                row = job.record({"runtime": "torch_npu", "streams": 3, "blocks": job.counts}, begin)
                for key in ("latent_sha256", "audio_sha256", "video_sha256"):
                    if paired and row[key] != paired[job.iteration][key]:
                        raise RuntimeError(f"{job.run}: BF16 {key} differs for seed {job.seed}")
                    if args.pipeline and row[key] != reference[job.iteration][key]:
                        raise RuntimeError(f"{job.run}: {key} differs from serial seed {job.seed}")
                    if original and row[key] != original[job.iteration][key]:
                        raise RuntimeError(f"{job.run}: {key} differs from Python seed {job.seed}")
            return dict(wall_s=wall, first_s=completed[0], completions_s=completed,
                        intervals_s=[b - a for a, b in zip(completed, completed[1:])],
                        per_clip_s=wall / size, clips_per_min=60 * size / wall,
                        latency_s=[job.end - job.begin for job in jobs])

        if args.pipeline or args.compare_bf16:
            batch("pipe-warmup", 0, 1, warmup=True)
        if args.compare_bf16:
            batch("bf16-warmup", 0, 1, warmup=True, paired=[rows[-1]])
            summary["isolated"] = []
            summary["bf16_isolated"] = []
            for i in range(min(2, args.runs)):
                summary["isolated"].append(batch("isolated", i, 1))
                baseline = [r for r in rows if r["engine"] == "isolated"]
                summary["bf16_isolated"].append(batch("bf16-isolated", i, 1, paired=baseline))
        elif args.pipeline:
            summary["isolated"] = [batch("isolated", i, 1) for i in range(min(2, args.runs))]
        summary["pipeline"] = batch("pipeline", 0, args.runs)
        if args.compare_bf16:
            baseline = [r for r in rows if r["engine"] == "pipeline"]
            summary["bf16_pipeline"] = batch("bf16-pipeline", 0, args.runs, paired=baseline)
            summary["bf16_speedup"] = summary["pipeline"]["wall_s"] / summary["bf16_pipeline"]["wall_s"]
            summary["verified_pairs"] = len(baseline)
            print("BF16 PIPELINE", summary["bf16_pipeline"], flush=True)
        if reference:
            serial_s = sum(row["total_s"] for row in reference)
            summary["serial_s"] = serial_s
            summary["throughput_speedup"] = serial_s / summary["pipeline"]["wall_s"]
            summary["verified_pairs"] = len(reference)
        print("PIPELINE", summary["pipeline"], flush=True)
    if peer:
        peer.send(op="finish")
        route = peer.read("verified")["route"]
    else:
        route = audit.verify()
    summary.update(route=route, ltx_blocks=fine["placement"].placement)
    write_json(out / "summary.json", summary)
    print("MEDIANS", medians, flush=True)


def main(*, prepared=None, assembly_s=0.0):
    args = arguments()
    with accelerator("npu", 1) as (device, _), torch.inference_mode():
        benchmark(args, device, prepared, assembly_s)


if __name__ == "__main__":
    main()

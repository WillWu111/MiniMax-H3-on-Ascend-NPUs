"""Control channel between resident Torch hosts. Tensor handoff is still the two release .pt files."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

# A cold LTX load can take minutes. Limit idle time per message, not per batch.
IDLE_TIMEOUT = 900


class Peer:
    def __init__(self, stream):
        self.stream = stream

    def send(self, **data):
        self.stream.write(json.dumps(data, allow_nan=False).encode() + b"\n")
        self.stream.flush()

    def read(self, op=None, job=None):
        packet = self.stream.readline()
        if not packet:
            raise RuntimeError("Resident peer exited before completing the request")
        data = json.loads(packet)
        if op is not None and (data.get("op"), data.get("job")) != (op, job):
            raise RuntimeError(f"Expected {op} for {job}, received {data.get('op')} for {data.get('job')}")
        return data


def serve(args, generate, verify):
    # Start a clean interpreter, not a fork of the already initialized NPU
    # runtime. Keep the LTX allocator and the Python interpreter lock private.
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    devices = visible.split(",") if visible else []
    if len(devices) != 2 or not all(d.isdecimal() for d in devices) or int(devices[0]) == int(devices[1]):
        raise ValueError("Set ASCEND_RT_VISIBLE_DEVICES to exactly two distinct physical NPUs")
    second = devices[1]
    env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=second)
    with ExitStack() as stack:
        host, worker = (stack.enter_context(sock) for sock in socket.socketpair())
        host.settimeout(IDLE_TIMEOUT)
        cmd = [sys.executable, "-u", "-m", "h3_release.stage_worker", str(worker.fileno())]
        with subprocess.Popen(cmd, env=env, pass_fds=(worker.fileno(),)) as child:
            worker.close()
            try:
                with host.makefile("rwb") as stream:
                    peer = Peer(stream)
                    peer.send(args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
                    while True:
                        packet = peer.read()
                        if packet["op"] == "finish":
                            peer.send(op="verified", route=verify())
                            break
                        if packet["op"] != "generate":
                            raise RuntimeError("Unknown H3 task")
                        generate(peer, packet)
                if child.wait(timeout=120):
                    raise RuntimeError(f"LTX worker failed: {child.returncode}")
            except BaseException:
                host.close()
                # Closing the channel wakes a worker waiting on an RPC.
                # A failed worker should get a chance to print its traceback.
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        child.kill()
                raise


def main():
    from .resident import benchmark
    from .runtime import accelerator
    import torch

    with socket.socket(fileno=int(sys.argv[1])) as sock, sock.makefile("rwb") as stream:
        sock.settimeout(IDLE_TIMEOUT)
        peer = Peer(stream)
        args = argparse.Namespace(**peer.read()["args"])
        for field in ("assets", "prompt_file", "h3_text_cache", "ltx_text_cache", "output"):
            setattr(args, field, Path(getattr(args, field)))
        with accelerator("npu", 1) as (device, _), torch.inference_mode():
            benchmark(args, device, peer=peer)


if __name__ == "__main__":
    main()

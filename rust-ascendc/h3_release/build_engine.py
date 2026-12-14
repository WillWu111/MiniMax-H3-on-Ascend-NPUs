"""Build the Rust scheduler. --npu enables resident torch_npu stream control."""
import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .engine import _load


def _npu_args(source, temp):
    import torch

    spec = importlib.util.find_spec("torch_npu")
    if spec is None or not spec.origin:
        raise RuntimeError("--npu requires the inference environment's torch_npu")
    npu = Path(spec.origin).resolve().parent
    libtorch = Path(torch.__file__).resolve().parent
    obj = Path(temp) / "npu_stream.o"
    subprocess.run([
        os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-fPIC",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
        f"-I{libtorch}/include", f"-I{libtorch}/include/torch/csrc/api/include",
        f"-I{npu}/include", "-c", str(source / "npu_stream.cpp"), "-o", str(obj),
    ], check=True)
    flags = [obj, f"-L{npu}/lib", f"-L{libtorch}/lib", "-ltorch_npu", "-ltorch_cpu", "-lc10", "-lstdc++"]
    return ["--cfg", "h3_npu", *(f"-Clink-arg={flag}" for flag in flags)]


def _build_bf16(source, temp):
    """Build optional dav-2201 vector kernels and their torch_npu dispatcher."""
    import torch
    import torch_npu

    cann = Path(os.environ["ASCEND_HOME_PATH"])
    npu = Path(torch_npu.__file__).resolve().parent
    torch_root = Path(torch.__file__).resolve().parent
    names = ("mod", "rope", "swiglu")
    libraries = []
    for name in names:
        so = Path(temp) / f"libh3_{name}.so"
        subprocess.run([
            str(cann / "bin/bisheng"), "-xasc", "--npu-arch=dav-2201", "-O3",
            "-std=c++17", "-shared", "-fPIC", f"-I{cann}/include",
            f"-I{cann}/include/ascendc/basic_api", str(source / f"{name}_kernel.cpp"),
            f"-L{cann}/lib64", "-lascendcl", "-lruntime", "-o", str(so),
        ], check=True)
        libraries.append(so)
    host = Path(temp) / "libh3_bf16.so"
    subprocess.run([
        os.environ.get("CXX", "c++"), "-O2", "-std=c++17", "-shared", "-fPIC",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
        f"-I{torch_root}/include", f"-I{torch_root}/include/torch/csrc/api/include",
        f"-I{npu}/include", f"-I{npu}/include/third_party/acl/inc", f"-I{cann}/include",
        str(source / "bf16_ops.cpp"), f"-L{npu}/lib", f"-L{torch_root}/lib",
        "-ltorch_npu", "-ltorch_cpu", "-lc10", f"-L{temp}", "-Wl,-rpath,$ORIGIN",
        *(f"-lh3_{n}" for n in names), "-o", str(host),
    ], check=True)
    torch.ops.load_library(str(host))
    return [*libraries, host]


def main():
    package = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npu", action="store_true", help="Build the torch_npu resident queue")
    parser.add_argument("--bf16", action="store_true", help="Include Ascend 910B3 BF16 operators")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.bf16 and not args.npu:
        parser.error("--bf16 requires --npu")
    filename = "libh3_engine_npu.so" if args.npu else "libh3_engine.so"
    output = (args.output or package / filename).expanduser().resolve()
    if args.npu and output == (package / "libh3_engine.so").resolve():
        parser.error("Keep the NPU engine separate from the portable scheduler")
    output.parent.mkdir(exist_ok=True, parents=True)
    # Never truncate an already mapped library when rebuilding on a shared host.
    with TemporaryDirectory(dir=output.parent) as tmp:
        library = Path(tmp) / "libh3_engine.so"
        kernels = _build_bf16(package / "native", tmp) if args.bf16 else []
        options = _npu_args(package / "native", tmp) if args.npu else []
        subprocess.run([os.environ.get("RUSTC", "rustc"), "--edition=2021", "-O", "--crate-type=cdylib",
                        *options, str(package / "native/engine.rs"), "-o", str(library)], check=True)
        lib = _load(str(library))
        if args.npu and not hasattr(lib, "h3_queue_open"):
            raise RuntimeError("Missing Rust NPU queue")
        for kernel in kernels:
            kernel.replace(output.parent / kernel.name)
        library.replace(output)
    print(output)


if __name__ == "__main__":
    main()

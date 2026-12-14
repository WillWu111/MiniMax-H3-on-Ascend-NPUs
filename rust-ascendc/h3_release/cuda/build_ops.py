"""Build the optional CUDA RoPE library; no Torch headers or GPU required."""
import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arch", default="all-major", help="nvcc architecture, e.g. all-major or native")
    args = parser.parse_args()
    home = os.environ.get("CUDA_HOME")
    nvcc = str(Path(home) / "bin/nvcc") if home else "nvcc"
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        library = Path(tmp) / "libh3_ops.so"
        subprocess.run([nvcc, "-std=c++17", "-O3", "--fmad=false", "-shared", "-Xcompiler=-fPIC",
                        f"-arch={args.arch}", str(Path(__file__).with_name("rope.cu")), "-o", str(library)],
                       check=True)
        library.replace(output)
    print(output)


if __name__ == "__main__":
    main()

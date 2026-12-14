# Ascend-H3: Rust + C++ / Ascend C

This directory contains a separate inference implementation for the **BF16 half-124** route on two Ascend 910B3 NPUs. The [original implementation](../h3_release/) and [original Quickstart](../README.md#quickstart) remain in the repository root. Run this version from this directory, not the root.

## Garden Portrait

[![A frame from the optimized Garden Portrait run](videos/garden-portrait.jpg)](videos/garden-portrait.mp4)

[Optimized output (MP4)](videos/garden-portrait.mp4) · [Original project showcase (MP4)](../frontend/public/assets/showcase/08_garden_woman.mp4) · [Prompt](../prompts/figure1/08-garden-portrait.txt) · [Benchmark data](garden-benchmark.json)

The optimized video is the untouched output of the timed run, with audio: 1344 × 768, 121 frames at 24 fps, seed 42. Its SHA-256 matches a fresh run of the [upstream Quickstart at e92161a](https://github.com/WillWu111/MiniMax-H3-on-Ascend-NPUs/tree/e92161a70c4b91585139886ba837f97d7fc4d966). The separately published showcase is **not** that reference run.

```text
ee45e5c5f197cabcac00907b06a10a3cafaafa1fb9ed0cde25f67465f857bfb5  videos/garden-portrait.mp4
```

| Warm single-clip measurement | Run 1 | Run 2 | Mean |
| --- | ---: | ---: | ---: |
| Original operators, Python scheduling | 43.03 s | 40.44 s | 41.74 s |
| Fused BF16 operators, Rust asynchronous pipeline | 36.64 s | 36.71 s | 36.67 s |

Both rows use the same two resident models, one per card, in one benchmark session. Each path was warmed before measurement. Timing includes the complete clip through encoding and validation, excluding model setup and text preparation. The first row uses the Python entries in `rows`; the second uses `isolated[].wall_s`. These are two runs per path, not a cold-start comparison or an estimate for other hardware.

## Run from source

Use the [original environment and assets](../INFERENCE.md#install-and-configure), including the matching torch_npu, CANN and the VSA and SOL libraries. Use the separate base, FastH3 and half-student files, not an offline merged export. Configure `assets.local.json` at the repository root. The optional kernels here target Ascend 910B3 (`dav-2201`); they require a Rust compiler with edition 2021 support, a C++17 compiler and the CANN `bisheng` toolchain. The measured setup used CANN 9.0.1 and PyTorch 2.10.

Start at the repository root in a fresh shell with the inference environment active. Do not install a second package over the original. Both versions use the module name `h3_release`.

```bash
cd rust-ascendc
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
unset H3_RUST_LIBRARY
python -m h3_release.build_engine
python -m h3_release.build_engine --npu --bf16
python -m unittest discover -s tests -v
```

Use allocated device IDs in place of the examples. Prepare the fixed LTX context and the prompt-specific H3 cache once, or use matching existing caches. Choose new output directories.

```bash
prompt=../prompts/figure1/08-garden-portrait.txt
assets=../assets.local.json
ASCEND_RT_VISIBLE_DEVICES=0 python -m h3_release prepare-text \
  --component ltx --assets "$assets" --text-device npu:0 --output caches/ltx
python -m h3_release prepare-text --component h3 --assets "$assets" \
  --text-device cpu --prompt-file "$prompt" --output caches/garden

export ASCEND_RT_VISIBLE_DEVICES=0,1
python -m h3_release.resident --assets "$assets" --prompt-file "$prompt" \
  --h3-text-cache caches/garden/h3_text.pt --ltx-text-cache caches/ltx/ltx_text.pt \
  --split-stages --engines rust --pipeline-only --bf16-ops \
  --warmups 1 --runs 1 --seed 42 --output runs/garden
```

The measured clip is `runs/garden/pipeline-00/video.mp4`. To overlap consecutive clips, use `--runs 5 --seed-stride 1` and a new output directory. For the table's benchmark, use `--split-stages --engines python rust --pipeline --bf16-ops --warmups 1 --runs 2 --seed 42 --seed-stride 0` in place of the last two lines and supply a new `--output`. To compare just the kernels with Rust in both paths, use `--pipeline-only --compare-bf16` instead of `--pipeline-only --bf16-ops`.

## What changes

- [Rust](h3_release/native/npu.rs) schedules H3, audio, refinement and media work with bounded queues and [torch_npu streams and events](h3_release/native/npu_stream.cpp). Torch still hosts the original model operations.
- The [C++ dispatcher](h3_release/native/bf16_ops.cpp) submits Ascend C kernels for [modulation and residuals](h3_release/native/mod_kernel.cpp), [rotary embeddings](h3_release/native/rope_kernel.cpp) and [SwiGLU](h3_release/native/swiglu_kernel.cpp). Omit `--bf16-ops` to disable the fused path.
- The model route remains H3 at 672 × 384, four updates, LBH ×2, Mapper, LTX 2.5 with three SOL updates, LTX video VAE and the H3 waveform. No extra quantization or alternative super-resolution model is used.
- No weights, text caches, machine-specific binaries or private launch scripts are included. See [asset sources and notices](../ASSETS.md).

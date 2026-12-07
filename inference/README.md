# Ascend-H3

MiniMax-H3 generates a coarse video and its audio. A frozen H3 latent upsampler and H3-to-LTX Mapper prepare the video for three SOL-attention LTX 2.5 denoising updates. [Project page](https://willwu111.github.io/MiniMax-H3-on-Ascend-NPUs/)

![Ascend-H3 video examples spanning portraits, wildlife, stylized scenes, and landscapes](assets/teaser.webp)

| Profile | H3 coarse stage | LTX fine stage | Input → output frames | Devices per node |
| --- | --- | --- | --- | --- |
| `third` | 448×256, **dense**, 40 blocks, pDMD+GAN G200, 2 updates | ×3 upsampler, Mapper, SOL, 3 updates | 124 → 121 | 1 NPU or 1 GPU |
| `half` | 672×384, **VSA**, 50 blocks, pDMD+GAN G50, 4 updates | ×2 upsampler, Mapper, SOL, 3 updates | 124 → 121 or 345 → 345 | 1, 2, 4, or 8 NPUs or GPUs |

## Method

![Coarse-to-fine architecture with cross-resolution distribution matching distillation and Bézier-inspired refinement](assets/architecture.png)

Both profiles output 1344×768 at 24 fps. The first LTX forward predicts a clean latent. The pipeline mixes 0.4 of the mapped H3 latent with 0.6 of the predicted clean latent, re-noises the result to σ = 0.725 using the original video Gaussian, and finishes the two remaining Euler updates. LTX video uses the schedule `(0.909375, 0.725, 0.421875, 0)` and the original distilled LoRA at strength 0.8. Stage 1 generates the audio. Stage 2 encodes that waveform as a clean audio condition and holds it fixed at σ = 0 throughout its three LTX forwards. The MP4 uses the Stage 1 waveform.

## Install and configure

1. Prepare a Python 3.11+ worker environment with FFmpeg and FFprobe on `PATH`. Install the MiniMax-H3-enabled Diffusers and Transformers sources from the H3 model release and the LTX 2.5 sources that expose `ltx_core`, `ltx_pipelines`, and `ltx_trainer`. Use the Sana `Sol-H3-Spark` runtime for the frozen Mapper and upscaler. [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) · [LTX-2](https://github.com/Lightricks/LTX-2) · [Sana and Sol](https://github.com/NVlabs/Sana)
2. For Ascend 910B3, use the project VSA v3 and SOL R5 packages built against the target Torch and CANN ABI. The reference kernel environment is CANN 9.0.1, PyTorch 2.10.0, and torch-npu 2.10.0.post2. For CUDA, install the compatible FastVideo VSA code and kernel and CUDA Triton SOL. Multi-GPU operation also requires vLLM-Omni and the LTX multi-GPU kernel package. [FastVideo](https://github.com/hao-ai-lab/FastVideo) · [vLLM-Omni FastVideo VSA recipe](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/diffusion/attention_backends/fastvideo_vsa/)
3. Install this package with `python -m pip install -e .`. Copy [assets.example.json](assets.example.json) to `assets.local.json` and fill in the local model and kernel paths. Paths are relative to the manifest unless absolute. The checkpoint SHA256 pins in the CLI distinguish the two student exports. [Asset identities and notices](ASSETS.md)

The launcher can encode both text contexts locally. Use `--h3-text-cache` for a prompt-bound Qwen cache and `--ltx-text-cache` for a post-connector AV cache of the fixed SOL quality prompt. Reusing the fixed LTX context avoids reloading Gemma for each request. By default text encoding is on CPU. Use `--text-device cuda:0` or `--text-device npu:0` when that device has enough memory for the encoder.

## Run

Inspect a recipe and check the files before loading the models.

```bash
python -m h3_release profile --profile third --backend npu
python -m h3_release doctor --profile half --backend npu --devices 8 --assets assets.local.json
```

Single NPU with the dense 40-block G200 coarse stage.

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python -m h3_release run \
  --profile third --backend npu --assets assets.local.json \
  --prompt "A red kite drifts above a grassy hillside." --seed 42 --output runs/third-npu
```

Four NPUs with the half-resolution G50 recipe. Set `--devices 2` or `--devices 8` and select the corresponding visible devices for other multi-card runs.

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python -m h3_release run \
  --profile half --backend npu --devices 4 --frames 345 --assets assets.local.json \
  --quantize --precompute-adaln \
  --prompt "A red kite drifts above a grassy hillside." --seed 42 --output runs/half-npu
```

The CUDA example uses two local GPU ranks. Set `--devices 1`, `--devices 4`, or `--devices 8` with the corresponding mask to change the device count.

```bash
export H3_FASTVIDEO_ROOT=$PWD/external/FastVideo
CUDA_VISIBLE_DEVICES=0,1 python -m h3_release run \
  --profile half --backend cuda --devices 2 --assets assets.local.json \
  --prompt "A red kite drifts above a grassy hillside." --seed 42 --output runs/half-cuda
```

The output directory contains `video.mp4`, `request.json`, and per-stage receipts. The CLI runs H3 and LTX in consecutive subprocesses so their device allocations can be released between stages. On shared nodes select granted device IDs before invoking the launcher.

## Ascend coarse-stage options

The two switches are independent and apply to the half-resolution H3 stage on Ascend.

| Options | Effect |
| --- | --- |
| `--quantize` / `--no-quantize` | Selects W8A8 base projections with a floating-point student LoRA delta, or BF16 base projections. The BF16 route uses block offloading. |
| `--precompute-adaln` / `--no-precompute-adaln` | Caches the four denoising steps' AdaLN projections, or computes each projection during the forward pass. |

Both options default to enabled on 2, 4, and 8 NPUs and disabled on one NPU. The `profile` and `doctor` commands show resolved settings. Generation records them in `request.json` and reports the actual quantized and precomputed projection counts in `stage1.json`.

## Parallel routes and validation

- **Ascend half, 2, 4, or 8 devices** uses the BF16 post-QKV HCCL Ulysses path. The H3 policy selects direct packing at 124 input frames and paired KV64 at 345. LTX shards the video sequence and redistributes video attention heads, with the audio branch replicated. The single-device VSA auto dispatcher selects by actual geometry, including prompt length. Its configured V2 fallback is part of the released dispatcher.
- **CUDA half, 2, 4, or 8 devices** uses the vLLM-Omni Ulysses collective for H3's post-QKV exchange and original FastVideo VSA. LTX uses the upstream sequence-parallel builder and original SOL Triton. Select GPUs with CUDA peer access for the LTX exchange. Each rank holds a resident LTX model replica. The collective interface was checked against the linked revision. [vLLM-Omni Ulysses implementation](https://github.com/vllm-project/vllm-omni/blob/053b115d0a92fa746b44a6b97308c5a50c4d7b02/vllm_omni/diffusion/attention/parallel/ulysses.py)
- **CUDA single device** uses the upstream LTX CPU weight streaming mode. Set `H3_LTX_CUDA_OFFLOAD=none` if the full LTX transformer fits in device memory.
- **Validation scope** covers locally checked profile and fusion contracts, CPU numerical or collective tests, and separate historical hardware runs of the attention and communication routes. See [validation notes](VALIDATION.md) for the new package's device smoke results and the exact scope of prior measurements.

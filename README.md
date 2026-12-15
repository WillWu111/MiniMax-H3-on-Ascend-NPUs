<h1 align="center">
  MiniMax-H3 on Ascend NPUs<br>
  Comprehensive Optimization for Efficient Deployment
</h1>

<p align="center">
  <strong>Yunfeng Wu</strong><sup>1,2,*</sup>&nbsp;&nbsp;
  <strong>Liwei Xu</strong><sup>1,*</sup>&nbsp;&nbsp;
  <strong>Zihao He</strong><sup>1</sup>&nbsp;&nbsp;
  <strong>Songhua Liu</strong><sup>1,†</sup>
</p>

<p align="center">
  <a href="https://vi.sjtu.edu.cn/index.php/articles/bulletin/13">
    <img src="assets/sjtu-logo.png" height="94" alt="Shanghai Jiao Tong University logo">
  </a>
  &nbsp;&nbsp;
  <a href="https://www.hku.hk/en/about-hku/university-identity/basic-specifications">
    <img src="assets/hku-logo.jpg" height="94" alt="The University of Hong Kong logo">
  </a>
</p>

<p align="center">
  <sup>1</sup> School of Artificial Intelligence, Shanghai Jiao Tong University<br>
  <sup>2</sup> The University of Hong Kong
</p>

<p align="center">
  <sup>*</sup> Equal contribution &nbsp;·&nbsp;
  <sup>†</sup> Corresponding author (<a href="mailto:liusonghua@sjtu.edu.cn">liusonghua@sjtu.edu.cn</a>)
</p>

<p align="center">
  <a href="https://willwu111.github.io/MiniMax-H3-on-Ascend-NPUs/"><img src="https://img.shields.io/badge/Project%20Page-2563eb" alt="Project Page"></a>
  <a href="https://arxiv.org/pdf/2612.09934"><img src="https://img.shields.io/badge/arXiv-2612.09934-b31b1b?logo=arxiv&amp;logoColor=white" alt="arXiv paper 2612.09934"></a>
  <a href="https://huggingface.co/aaaaxiaoxu/Ascend-H3"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Faaaaxiaoxu%2FAscend-H3%3Fexpand%3DdownloadsAllTime&amp;query=%24.downloadsAllTime&amp;label=Hugging%20Face&amp;suffix=%20downloads&amp;color=ffd21e&amp;logo=huggingface" alt="Hugging Face all-time downloads for Ascend-H3"></a>
  <a href="https://www.modelscope.cn/models/aaaaxiaoxu/Ascend-H3"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fwww.modelscope.cn%2Fapi%2Fv1%2Fmodels%2Faaaaxiaoxu%2FAscend-H3&amp;query=%24.Data.Downloads&amp;label=ModelScope&amp;suffix=%20downloads&amp;color=624aff" alt="ModelScope downloads for Ascend-H3"></a>
  <a href="https://github.com/WillWu111/MiniMax-H3-on-Ascend-NPUs/stargazers"><img src="https://img.shields.io/github/stars/WillWu111/MiniMax-H3-on-Ascend-NPUs?style=flat&amp;logo=github&amp;label=Stars" alt="GitHub stars"></a>
</p>

https://github.com/user-attachments/assets/81761903-e8d5-4ec2-8d0f-eb1612e9be1c

[Figure 1 prompts for reproduction](prompts/figure1/README.md)

## 🔥 News

- **2026-12-14**: Released a [Rust pipeline with fused Ascend C kernels](rust-ascendc/) for two Ascend 910B3 NPUs. In the [Garden Portrait benchmark](rust-ascendc/README.md#garden-portrait), mean latency fell from **41.74 s to 36.67 s** with byte-identical MP4 output (two warm runs per configuration).
- **2026-12-13**: Enabled [AdaLN precomputation](INFERENCE.md#stage-1-adaln-and-quantization) by default for both profiles. The new [`merge-lora` command](INFERENCE.md#merge-fasth3-weights-locally) lets you merge FastH3 and student adapters once instead of at every startup.
- **2026-12-09**: Published the [VSA v3 and SOL R5 kernel sources](kernels/) with build instructions. Ascend-H3 weights are available on [Hugging Face](https://huggingface.co/aaaaxiaoxu/Ascend-H3) and [ModelScope](https://www.modelscope.cn/models/aaaaxiaoxu/Ascend-H3).
- **2026-12-08**: Added a link to the [paper](https://arxiv.org/abs/2612.09934) and its BibTeX citation. The [inference package](h3_release/) now installs from the repository root.
- **2026-12-07**: Released the [`third` and `half` inference pipelines](INFERENCE.md) for Ascend NPUs and NVIDIA GPUs. LTX 2.5 keeps the H3 audio fixed while refining the video.

## Introduction

Ascend-H3 accelerates MiniMax-H3 video generation with a coarse-to-fine pipeline. A distilled H3 generator produces a low-resolution video draft and its audio. An LTX 2.5 refiner adds high-resolution detail while using the mapped draft to guide the composition. On Ascend NPUs, the pipeline also optimizes sparse attention kernels and communication across devices.

The project benchmarks measure single-device, end-to-end speedups over MiniMax-H3 at **1344 × 768**.

**Ascend 910B** reaches $\textcolor{red}{\mathbf{24.7\times}}$ at 124 frames and $\textcolor{red}{\mathbf{66.3\times}}$ at 345 frames.\
**NVIDIA A100** reaches $\textcolor{red}{\mathbf{14.8\times}}$ at 124 frames and $\textcolor{red}{\mathbf{48.1\times}}$ at 345 frames.

## Contributions

- **NPU-efficient sparse attention.** We pack selected KV64 blocks into KV128 tiles and compact valid boundary tokens to improve Ascend Cube utilization while retaining VSA's routing.
- **Cross-resolution training and refinement.** A frozen latent upsampler connects the low-resolution student to a full-resolution teacher for distribution matching. Adversarial supervision improves the coarse draft directly, and Bézier-inspired refinement uses that draft to guide high-resolution detail.
- **Device-aware inference.** We combine tensor-parallel attention with sequence-parallel FFNs and schedule communication around the QKV projection based on the number of devices.

## Method

![Cross-resolution distribution matching distillation and Bézier-inspired refinement](assets/architecture.png)

**(a) Cross-resolution distillation.** The H3 student establishes scene layout and motion at low resolution. During training, a frozen LBH upsampler lifts the student's clean video latent to the teacher's resolution. The teacher and fake-score network evaluate the same noisy high-resolution latent to construct the projected distillation update. A discriminator compares the student's clean coarse latents with real latents at the same resolution, giving direct feedback on draft artifacts.

**(b) Bézier-inspired refinement.** At inference, the upsampler and Mapper turn the coarse video latent into a clean LTX reference. After the first denoising prediction, we blend the estimated clean latent with that reference, re-noise the blend to the next noise level, and finish denoising. The reference acts as a control point that guides detail recovery while preserving the coarse composition.

**Ascend execution.** The VSA kernel packs selected KV64 blocks into KV128 Cube tiles, compacts valid boundary tokens, and shares the online softmax normalization across valid keys. The paper's multi-NPU design splits attention across heads and keeps feed-forward computation local to each token shard. It exchanges activations before QKV projection on two NPUs and after projection on four or eight NPUs.

<table>
  <tr>
    <th align="center">VSA kernel</th>
    <th align="center">Multi-NPU communication</th>
  </tr>
  <tr>
    <td align="center" valign="middle">
      <a href="assets/vsa-kernel.png">
        <img src="assets/vsa-kernel.png" width="420" alt="VSA packs selected KV64 blocks into Ascend KV128 compute tiles for online softmax.">
      </a>
    </td>
    <td align="center" valign="middle">
      <a href="assets/multi-device.png">
        <img src="assets/multi-device.png" width="420" alt="The paper's communication schedules place exchanges before QKV for two NPUs and after QKV for four or eight NPUs.">
      </a>
    </td>
  </tr>
</table>

## Our Coarse-to-Fine Results

![Frame sequences for the one-third-resolution, half-resolution, and original pipeline, showing a basalt coast, porch portrait, and model sailboat](assets/figure-22.webp)

*The columns show one-third-resolution, half-resolution, and original pipeline outputs from left to right.*

## Inference Code

| Profile | H3 coarse stage | Input frames | NPU or GPU |
| --- | --- | --- | --- |
| **1/3** (`third`) | Dense · 2 steps | 124 | 1 device |
| **1/2** (`half`) | VSA · 4 steps | 124 or 345 | 1, 2, 4, or 8 devices |

### Quickstart

Use Python 3.11+, FFmpeg, and FFprobe. Install the MiniMax-H3-enabled Diffusers and Transformers runtimes, LTX 2.5, and the Sana Sol-H3-Spark runtime. Run these commands from the repository root.

```bash
python -m pip install -e .
python -c 'import OpenImageIO' || \
  python -m pip install --no-deps --only-binary=:all: OpenImageIO==3.1.9.0
cp assets.example.json assets.local.json
```

Run these commands in the inference environment. The OpenImageIO wheel supplies the LTX media import while preserving the installed NumPy version. Put the weight bundle under `weights/` and set the runtime paths in `assets.local.json`. You can also point its weight paths at an existing download. `doctor` checks the media dependency and asset paths before a run.

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python -m h3_release prepare-text \
  --assets assets.local.json --component ltx --text-device npu:0 --output caches/ltx

python -m h3_release doctor --profile half --backend npu --assets assets.local.json \
  --ltx-text-cache caches/ltx/ltx_text.pt

ASCEND_RT_VISIBLE_DEVICES=0 python -m h3_release run \
  --profile half --backend npu --devices 1 --frames 124 --assets assets.local.json \
  --ltx-text-cache caches/ltx/ltx_text.pt \
  --prompt-file prompts/figure1/08-garden-portrait.txt --output runs/half-npu
```

The fixed LTX text cache is generated locally and can be reused for different video prompts. Qwen encodes each video prompt separately. For GPU, use `--backend cuda`, `CUDA_VISIBLE_DEVICES`, and `--text-device cuda:0` when preparing the cache. Set `H3_FASTVIDEO_ROOT` to your FastVideo checkout for half-resolution GPU inference. For multi-card half-resolution runs, set `--devices 2`, `4`, or `8` and select the matching visible devices.

Stage 1 precomputes the AdaLN projections for each denoising step by default on both profiles and backends. Use `--no-precompute-adaln` to compute them during denoising. W8A8 quantization is a separate option that defaults to enabled on multi-card half-resolution Ascend runs.

### Weights and kernels

The [Ascend-H3 weights on Hugging Face](https://huggingface.co/aaaaxiaoxu/Ascend-H3) provide the two student adapters, the Mapper, and the H3 upsampler. Supply the additional model and runtime assets below.

| Component | Required assets |
| --- | --- |
| **Shared** | MiniMax-H3 transformer and audio VAE, H3 upsampler and H3-to-LTX Mapper, LTX 2.5 22B Dev, distilled LoRA, and LTX audio/video VAEs |
| **1/3** | FM base adapter (`third_fm`, `fm.pt`) and two-step student (`third_student`) |
| **1/2** | FastH3 four-step VSA adapter (`fasth3`, `fasth3.safetensors`) and four-step student (`half_student`) |
| **Ascend** | SOL R5 for refinement and VSA v3 for half-resolution H3. [Source and build instructions](kernels/) |
| **CUDA** | SOL Triton for refinement and FastVideo VSA for half-resolution H3. Multi-card runs also use vLLM-Omni and LTX multi-GPU kernels. |

### Merge FastH3 weights locally

For half-resolution inference, merge the FastH3 and student adapters into a local transformer export once.

```bash
python -m h3_release merge-lora --assets assets.local.json --output weights/half-merged
```

Add `--half-premerged weights/half-merged` to the half-resolution run above to use that export. To merge and run in one command, pass `--merge-lora weights/half-merged` to `run`. It selects an export for the run's precision. Later launches can load a compatible export directly and skip the startup merge.

The fully merged export uses the BF16 route. Pass `--no-quantize` on multi-card Ascend. To use the released W8A8 recipe with its floating-point student delta, export with `--keep-student-lora` and keep the `half_student` file in your local assets. [More inference examples](INFERENCE.md#merge-fasth3-weights-locally)

Configure local paths under `paths` in the manifest. For text conditioning, supply the H3 text encoder and LTX Gemma assets or provide `--h3-text-cache` and `--ltx-text-cache`. The Ascend reference runtime uses CANN 9.0.1, PyTorch 2.10.0, and torch-npu 2.10.0.post2.

## Citation 📚

```bibtex
@misc{wu2026minimaxh3ascendnpus,
  title         = {{MiniMax-H3 on Ascend NPUs: Comprehensive Optimization for Efficient Deployment}},
  author        = {Yunfeng Wu and Liwei Xu and Zihao He and Songhua Liu},
  year          = {2026},
  eprint        = {2612.09934},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.09934}
}
```

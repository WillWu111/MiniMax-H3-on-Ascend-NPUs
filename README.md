<h1 align="center">Ascend-H3</h1>

<p align="center">
  <strong>MiniMax-H3 on Ascend NPUs</strong><br>
  Comprehensive Optimization for Efficient Deployment
</p>

<p align="center">
  <strong>Yunfeng Wu</strong><sup>1,2,*</sup>&nbsp;&nbsp;
  <strong>Liwei Xu</strong><sup>1,*</sup>&nbsp;&nbsp;
  <strong>Zihao He</strong><sup>1</sup>&nbsp;&nbsp;
  <strong>Songhua Liu</strong><sup>1,†</sup>
</p>

<p align="center">
  <a href="https://vi.sjtu.edu.cn/index.php/articles/bulletin/13">
    <img src="inference/assets/sjtu-logo.png" height="94" alt="Shanghai Jiao Tong University logo">
  </a>
  &nbsp;&nbsp;
  <a href="https://www.hku.hk/en/about-hku/university-identity/basic-specifications">
    <img src="inference/assets/hku-logo.jpg" height="94" alt="The University of Hong Kong logo">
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
  <a href="https://willwu111.github.io/MiniMax-H3-on-Ascend-NPUs/"><strong>Project Page</strong></a>
  &nbsp;·&nbsp; <a href="#method">Method</a>
  &nbsp;·&nbsp; <a href="#inference-code">Inference Code</a>
</p>

![Ascend-H3 video samples with portraits, wildlife, stylized scenes, and landscapes](inference/assets/teaser.webp)

## Method

![Cross-resolution distribution matching distillation and Bézier-inspired refinement](inference/assets/architecture.png)

**(a) Cross-resolution distillation** supervises the upsampled draft with distribution matching and applies adversarial supervision to the low-resolution draft. **(b) Bézier-inspired refinement** uses the mapped draft to guide high-resolution detail and preserve the coarse composition.

<table>
  <tr>
    <th align="center">VSA kernel</th>
    <th align="center">Multi-NPU communication</th>
  </tr>
  <tr>
    <td align="center" valign="middle">
      <a href="inference/assets/vsa-kernel.png">
        <img src="inference/assets/vsa-kernel.png" width="420" alt="VSA packs selected KV64 blocks into Ascend KV128 compute tiles for online softmax.">
      </a>
    </td>
    <td align="center" valign="middle">
      <a href="inference/assets/multi-device.png">
        <img src="inference/assets/multi-device.png" width="420" alt="The paper's communication schedules place exchanges before QKV for two NPUs and after QKV for four or eight NPUs.">
      </a>
    </td>
  </tr>
</table>

## Speedup and User Study

<table>
  <tr>
    <th align="center">Speedup on Ascend</th>
    <th align="center">User Study</th>
  </tr>
  <tr>
    <td align="center" valign="middle">
      <a href="inference/assets/speedup.png">
        <img src="inference/assets/speedup.png" width="400" alt="The paper's coarse-to-fine benchmarks report 24.7× and 25.6× end-to-end speedups at half and one-third resolution.">
      </a>
    </td>
    <td align="center" valign="middle">
      <a href="inference/assets/user-study.png">
        <img src="inference/assets/user-study.png" width="440" alt="Grouped bar charts of human preferences and GPT scores for video and audio quality across six models.">
      </a>
    </td>
  </tr>
  <tr>
    <td align="center">Single Ascend 910B, 124 frames at 1344×768.</td>
    <td align="center">Human preferences and GPT scores for video and audio quality.</td>
  </tr>
</table>

## Our Coarse-to-Fine Results

![Frame sequences for the one-third-resolution, half-resolution, and original pipeline, showing a basalt coast, porch portrait, and model sailboat](inference/assets/figure-22.webp)

*The columns show one-third-resolution, half-resolution, and original pipeline outputs from left to right.*

## Repository Layout

- [`frontend/`](frontend/README.md): Next.js project page, static media, and local development instructions.
- [`inference/`](inference/README.md): Ascend-H3 inference pipelines and setup instructions.

## Inference Code

| Profile | H3 coarse stage | Input frames | NPU or GPU |
| --- | --- | --- | --- |
| **1/3** (`third`) | Dense · 2 steps · G200 | 124 | 1 device |
| **1/2** (`half`) | VSA · 4 steps · G50 | 124 or 345 | 1, 2, 4, or 8 devices |

Both profiles use three-step LTX refinement with a Mapper weight of 0.4 and frozen audio conditioning at σ = 0.

### Quickstart

Use Python 3.11+, FFmpeg, and FFprobe. Install the MiniMax-H3-enabled Diffusers and Transformers runtimes, LTX 2.5, and the Sana Sol-H3-Spark runtime. Run these commands from the repository root.

```bash
cd inference
python -m pip install -e .
cp assets.example.json assets.local.json
```

Fill in the model and kernel paths in `assets.local.json`, then check the assets and run a prompt.

```bash
python -m h3_release doctor --profile half --backend npu --assets assets.local.json

ASCEND_RT_VISIBLE_DEVICES=0 python -m h3_release run \
  --profile half --backend npu --devices 1 --frames 124 --assets assets.local.json \
  --prompt "A red kite drifts above a grassy hillside." --output runs/half-npu
```

For GPU, use `--backend cuda` and `CUDA_VISIBLE_DEVICES`. Set `H3_FASTVIDEO_ROOT` to your FastVideo checkout for half-resolution GPU inference. For multi-card half-resolution runs, set `--devices 2`, `4`, or `8` and select the matching visible devices. On Ascend half-resolution runs, `--quantize` and `--precompute-adaln` are enabled by default with multiple cards. Disable them independently with `--no-quantize` or `--no-precompute-adaln`.

### Weights and kernels

| Component | Required assets |
| --- | --- |
| **Shared** | MiniMax-H3 transformer and audio VAE, H3 upsampler and H3-to-LTX Mapper, LTX 2.5 22B Dev, distilled LoRA, and LTX audio/video VAEs |
| **1/3** | FM4000 adapter (`third_fm`) and G200 student (`third_student`) |
| **1/2** | FastH3 four-step VSA adapter (`fasth3`) and G50 student (`half_student`) |
| **Ascend** | SOL R5 for refinement and VSA v3 for half-resolution H3 |
| **CUDA** | SOL Triton for refinement and FastVideo VSA for half-resolution H3. Multi-card runs also use vLLM-Omni and LTX multi-GPU kernels. |

Configure local paths under `paths` in the manifest. For text conditioning, supply the H3 text encoder and LTX Gemma assets or provide `--h3-text-cache` and `--ltx-text-cache`. The Ascend reference runtime uses CANN 9.0.1, PyTorch 2.10.0, and torch-npu 2.10.0.post2.

### Validation

`doctor` checks asset paths and pinned checksums. CPU tests cover tensor layouts, 2-, 4-, and 8-rank BF16 exchanges, and frozen audio across all three LTX forwards. The released entry point still awaits an end-to-end NPU or CUDA smoke run. Successful runs produce `video.mp4`, `request.json`, and per-stage receipts.

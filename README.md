# Ascend-H3

**MiniMax-H3 on Ascend NPUs — Comprehensive Optimization for Efficient Deployment**

[Project page](https://willwu111.github.io/MiniMax-H3-on-Ascend-NPUs/) · [Method](#method) · [Inference code](#inference-code)

![Ascend-H3 video samples with portraits, wildlife, stylized scenes, and landscapes](inference/assets/teaser.webp)

## Speedup on Ascend

<p align="center">
  <a href="inference/assets/speedup.png">
    <img src="inference/assets/speedup.png" width="640" alt="The paper reports 24.7× and 25.6× end-to-end speedups for the half- and one-third-resolution coarse-to-fine benchmarks.">
  </a>
</p>

*Paper benchmark on a single Ascend 910B with 124 frames at 1344×768. The chart compares full-resolution attention with coarse-to-fine variants using original and optimized VSA.*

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

## Figure 22 · Qualitative Results

![Figure 22 shows basalt coast, porch portrait, and model sailboat examples across one-third, half, and original resolution pipelines](inference/assets/figure-22.webp)

*Left to right: one-third-resolution, half-resolution, and original pipeline outputs.*

## Inference Code

**[Quickstart](inference/README.md#run)** · [Weights and kernels](inference/ASSETS.md) · [Validation](inference/VALIDATION.md)

| Profile | H3 coarse stage | Input frames | NPU or GPU |
| --- | --- | --- | --- |
| **1/3** | Dense · 2 steps · G200 | 124 | 1 device |
| **1/2** | VSA · 4 steps · G50 | 124 or 345 | 1, 2, 4, or 8 devices |

Both profiles use three-step LTX refinement with 0.4 Mapper fusion and frozen audio conditioning at σ = 0.

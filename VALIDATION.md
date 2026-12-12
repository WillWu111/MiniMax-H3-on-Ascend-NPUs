# Validation scope

## Release code

- Fourteen recipe, tensor, and Ascend route tests passed with PyTorch on CPU. They cover profile and worker launch selection for 1, 2, 4, and 8 ranks, all four quantization and AdaLN option combinations, AdaLN projection equivalence, VSA and SOL dispatch, H3 packing and Gaussian construction, and the 0.4 Mapper fusion update.
- A CPU test with the native LTX denoiser and a recording transformer checked all three forward inputs. The clean audio tokens were bit-identical across steps, with both audio sigma and token timesteps equal to zero and the video schedule intact.
- The archived 107-token H3 Qwen embedding and fixed LTX AV text cache passed the real cache loaders on CPU. The original LTX adapter header contains the expected 1,660 A/B pairs.
- Seven CUDA contract tests passed on CPU. They cover mocked 2-, 4-, and 8-rank Ulysses layouts, the vLLM-Omni call interface, three SOL updates at both frame lengths, and resource cleanup.
- H3 post-QKV exchange and LTX video TP/SP passed CPU Gloo BF16 collective checks at 2, 4, and 8 ranks. They cover H3's padded token sharding and Q/K/V/gate round trip, LTX's head exchange, and video-to-audio context gather. Mock Ascend builds checked all six VSA and seven SOL output targets with the real CMake source trees.
- Single-device smoke runs of `third` and `half` at commit `b190a218` completed H3, Mapper, three SOL updates, and complete audio and video decode on Ascend 910B3 and A100. They used 124-frame input and the same precomputed text, producing 121 frames at 1344 × 768 with stereo audio. The Ascend runs resumed the LTX worker after installing OpenImageIO 3.1.9.0 in the inference environment.
- The uncached CPU text check completed the H3 Qwen step. The LTX Gemma step reached the test's 410-second limit. The four video smoke runs used the reusable fixed LTX context. A separate single-910B3 check of `prepare-text --component ltx --text-device npu:0` generated finite BF16 video and audio contexts in about 49 seconds and reloaded them through the inference cache reader.
- The hardware smoke covers one device, one prompt, and 124-frame input. Multi-device and 345-frame paths have the CPU coverage described above.

```bash
python -m unittest discover -s tests -v
python -m unittest h3_release.cuda.test_contract -v
```

## Historical evidence used for integration

- Third G200 ran 40 dense H3 blocks, two denoising updates, and the video sigma schedule `1 → .8 → 0`. The original 0.4 Mapper fusion example uses the third G200 capture and a three-step LTX refiner.
- Half G50 ran 50 FastH3 VSA blocks with frozen gates, its continuing FM adapter, and four denoising updates. Native Ascend and CUDA SOL routes were measured on separate historical refiner jobs. Historical Tp/Sp measurements use the corresponding accelerator packages and their frozen prompt caches.
- The fast Ascend communication profile comes from the measured half-resolution post-QKV Ulysses runs and LTX video TP/SP runs. Some H3 microbenchmarks used FastH3 without the G50 adapter. The new W8A8 adapter wrapper quantizes the linear base and keeps the learned G50 low-rank contribution in its original floating-point path. The release has no latency claim transferred from the microbenchmarks.

Successful hardware runs write the requested student checksum, attention route and call counts, three LTX step timings, and the full audio/video decode receipt. CLI `doctor` checks asset paths and checksums.

# Assets and upstream notices

This code reads external weights from the local asset manifest. The project student exports, FM adapter, Mapper checkpoint, and base models are separate release assets.

| Asset | Required by | Identity |
| --- | --- | --- |
| `third_fm` | `third` | Rank-64 FM base adapter, staged as `fm.pt`. Retained projections are merged before loading the G200 student. SHA256 `ef40c3917a1313be85f30993324710d5c78fb14480dc2fce9061d80af259a5a4` |
| `third_student` | `third` | 40-block 2-step pDMD+GAN G200, 252 rank-128 A/B pairs. SHA256 `95c95a204a9c0984eb688df05b21ca92bfe3ff4f3cef91c847157c1c8693987e` |
| `fasth3` | `half` | Official 4-step VSA adapter, staged as `fasth3.safetensors`, with the trained gates. SHA256 `42dc502a2078f166c396a1fa75f29728d1844363652d345d5ef3e2b444ed6470` |
| `half_student` | `half` | FM6437 + FastH3 frozen-gate pDMD+GAN G50, 208 rank-64 A/B pairs. SHA256 `5746d163490c249551f81cd4b586616414587a20ed6928069209e1e752e5a147` |
| `h3_transformer`, `h3_audio_vae`, `h3_text_model` | Both | MiniMax-H3 Diffusers transformer, normalized audio VAE, and Qwen3VL processor/text encoder. The H3 text model may be supplied by an exact prompt-bound text cache. |
| `h3_upscaler`, `h3_upscaler_python`, `mapper`, `sana_runtime` | Both | Sol-H3 frozen latent bridge. `sana_runtime` names the directory containing the `runtime` package. |
| `ltx_transformer`, `ltx_lora`, `ltx_video_vae`, `ltx_audio_vae` | Both | LTX 2.5 22B Dev BF16 and distilled 450-step adapter, with the compatible LTX 2.5 video and audio VAEs. |
| `ltx_gemma` or `ltx_text_cache` | Both | Official packed Gemma BF16 projection checkpoint, or the fixed SOL quality prompt post-connector AV cache. The CLI accepts the cache via `--ltx-text-cache`. |

MiniMax-H3 and its released FastH3 VSA adapter use the MiniMax H3 Community License. LTX 2.5 model assets use the LTX 2.x Community License. Keep these model terms with the corresponding weight releases. [MiniMax-H3 model card](https://huggingface.co/MiniMaxAI/MiniMax-H3) · [FastH3 VSA model license](https://huggingface.co/FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree/blob/5ea076f35b84da4c3c82217112fa733d8eea2ae1/LICENSE) · [LTX 2.5 model card](https://huggingface.co/Lightricks/LTX-2.5)

The Ascend C kernel foundations are covered by the CANN Open Software License Agreement v2.0 in their source trees. Keep each kernel package's license and notices alongside it. The CUDA integrations call the FastVideo, vLLM-Omni, Sana, and LTX packages from their upstream distributions.

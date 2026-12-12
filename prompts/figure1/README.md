# Figure 1 prompts

These nine prompts are in the order shown in the paper's video grid, from left to right and top to bottom. [Paper appendix, pages 23–24](https://arxiv.org/pdf/2612.09934#page=23)

| Panel | Prompt |
| --- | --- |
| 1 | [Forest stream](01-forest-stream.txt) |
| 2 | [Sunlit portrait](02-sunlit-portrait.txt) |
| 3 | [Leopard](03-leopard.txt) |
| 4 | [Sunset portrait](04-sunset-portrait.txt) |
| 5 | [Title reveal in the snow](05-title-snow.txt) |
| 6 | [Title reveal in a garden](06-title-garden.txt) |
| 7 | [Title reveal in a meadow](07-title-meadow.txt) |
| 8 | [Garden portrait](08-garden-portrait.txt) |
| 9 | [Alpine lake](09-alpine-lake.txt) |

After [setting up the inference assets](../../INFERENCE.md#install-and-configure), run from the repository root and pass any of the files to `--prompt-file`.

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python -m h3_release run \
  --profile half --backend npu --frames 124 --assets assets.local.json \
  --prompt-file prompts/figure1/08-garden-portrait.txt --output runs/figure1-08
```

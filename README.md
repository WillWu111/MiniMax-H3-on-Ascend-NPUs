# Ascend-H3 Research Showcase

This is the Ascend-H3 research showcase built with the Next.js App Router.

```sh
npm ci
npm run dev
```

Use the localhost URL printed by Next.js. `npm run build` creates a static
export in `out/`.

## Inference code

The [Ascend-H3 inference package](inference/) provides the single-device
one-third-resolution Dense pipeline and the half-resolution VSA pipeline
on 1, 2, 4, or 8 NPUs or GPUs. The package documents the external weights
and native kernels, along with the Ascend W8A8 and AdaLN options.

## GitHub Pages

The deployment target is the
[Ascend-H3 project page](https://willwu111.github.io/MiniMax-H3-on-Ascend-NPUs/).
The workflow builds with the repository name as the URL prefix and deploys
the export on pushes to `main` after Pages is enabled.

For first-time setup, the repository owner or a maintainer must select **GitHub Actions**
under **Settings > Pages > Source**, then run **Deploy to GitHub Pages** on
`main` from the **Actions** tab.

To test the same export locally:

```sh
NEXT_PUBLIC_BASE_PATH=/MiniMax-H3-on-Ascend-NPUs npm run build
```

Serve the contents of `out/` under `/MiniMax-H3-on-Ascend-NPUs/` to match
the production URL.

## Site Details

The entry point is `app/page.tsx`. Motion handles counters and local transitions.
Lenis smooths desktop wheel
scrolling and is disabled on touch and with reduced motion. React Three Fiber
renders the rotatable VSA scene and pauses its continuous frame loop offscreen.
Tailwind CSS and shadcn/ui provide styling and accessible controls.

The project title over the opening film uses [React Bits Stroke Text](https://reactbits.dev/text-animations/stroke-text).
The optimization cards use [React Bits Logo Loop](https://reactbits.dev/animations/logo-loop),
with a static layout when reduced motion is enabled.
The component registry also supplies React Bits Spotlight Card, Magic UI
Number Ticker, Border Beam and Animated Beam, and Aceternity UI Glowing Effect.
Vendored component notices: [React Bits](components/LogoLoop.LICENSE.md),
[Magic UI](components/ui/magic-ui.LICENSE.md), and [shadcn/ui](components/ui/shadcn.LICENSE.md).
The UI palette is charcoal `#0F0F0F`, graphite `#282828`, and acid lime `#E1FD09`.

The Mountain Lake MP4 fills the first viewport behind the project title and
actions, with a pause control for the background motion. Bubble Menu handles navigation;
Animated Content reveals sections, while Lenis handles desktop scroll
interpolation. The system cursor is unchanged. Star Border wakes on interaction
for ordinary controls. The full-width Dome Gallery opens 33 original MP4s:
the initial nine clips plus 24 cases from Figures 19–22. The
three Figure 22 cases use the half-resolution Ascend-H3 pipeline. Figure,
row, case ID, pipeline, and media checksum are retained in the manifest.

Case Studies pairs Sol-H3 and Ascend-H3 in synchronized split view for all
six scenarios. Three Ascend-H3 outputs are same-prompt candidates, not
confirmed exact Figure 7 video versions. `app/media.json` retains their
provenance and checksums.
Performance workloads (124/345 frames) are independent of the visual clips.
Method opens with the original Figure 4(a) from the paper, followed by
the CR-DMD training flow.

The repository contains the website, its displayed media, and the inference
code. The deployment panel uses actual paper figure stills.

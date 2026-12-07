# Ascend-H3 Project Page

This directory contains the Next.js site and the media served on the
[Ascend-H3 project page](https://willwu111.github.io/MiniMax-H3-on-Ascend-NPUs/).

## Local Development

From the repository root:

```sh
cd frontend
npm ci
npm run dev
```

Run `npm run build` from `frontend/` to produce a static export in
`frontend/out/`. To reproduce the production URL prefix:

```sh
NEXT_PUBLIC_BASE_PATH=/MiniMax-H3-on-Ascend-NPUs npm run build
```

Serve the contents of `out/` under `/MiniMax-H3-on-Ascend-NPUs/` to match
the public URL.

## Deployment

The [Pages workflow](../.github/workflows/pages.yml) builds from this directory
and deploys frontend changes pushed to `main`. Changes only to inference code
do not trigger a site deployment.

The site entry point is `app/page.tsx`. `app/media.json` records the showcase
and split-view assets, their checksums, and any candidate clips.

Vendored component notices: [React Bits](components/LogoLoop.LICENSE.md),
[Magic UI](components/ui/magic-ui.LICENSE.md), and
[shadcn/ui](components/ui/shadcn.LICENSE.md).

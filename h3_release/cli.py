"""Command line for a local, single-node coarse-to-fine request."""

import argparse
from importlib import import_module
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .assets import read_assets, verify_assets
from .profiles import (
    FPS, HEIGHT, LTX_SIGMAS, MAPPER_WEIGHT, SOL_TAUS, SUPPORTED_DEVICE_COUNTS, WIDTH,
    resolve_h3_optimizations, validate_route,
)
from .runtime import write_json


def _route_args(parser):
    parser.add_argument("--profile", choices=("third", "half"), required=True)
    parser.add_argument("--backend", choices=("npu", "cuda"), required=True)
    parser.add_argument("--devices", type=int, default=1, choices=SUPPORTED_DEVICE_COUNTS)
    parser.add_argument("--frames", type=int, default=124, choices=(124, 345), help="H3 input frame count")
    parser.add_argument("--quantize", action=argparse.BooleanOptionalAction,
                        help="Use W8A8 coarse H3 linears on half-resolution Ascend")
    parser.add_argument("--precompute-adaln", action=argparse.BooleanOptionalAction,
                        help="Precompute coarse H3 AdaLN projections (enabled by default)")


def _asset_args(parser, *, merge_before_run=False):
    parser.add_argument("--assets", type=Path, required=True, help="JSON file mapping asset names to local paths")
    parser.add_argument("--h3-text-cache", type=Path, help="Optional prompt-bound Qwen BF16 cache")
    parser.add_argument("--ltx-text-cache", type=Path, help="Optional post-connector fixed-prompt AV cache")
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--half-premerged", type=Path, metavar="DIR",
                            help="Load a local premerged half-resolution checkpoint")
    if merge_before_run:
        checkpoint.add_argument("--merge-lora", type=Path, metavar="DIR",
                                help="Prepare a local half checkpoint once and run inference with it")


def _prompt_args(parser, *, required):
    text = parser.add_mutually_exclusive_group(required=required)
    text.add_argument("--prompt")
    text.add_argument("--prompt-file", type=Path)


def _read_prompt(args):
    prompt = args.prompt
    if args.prompt_file is not None:
        prompt = args.prompt_file.read_text(encoding="utf-8").rstrip("\n")
    if prompt is None or not prompt.strip():
        raise ValueError("Provide a nonempty text prompt with --prompt or --prompt-file")
    return prompt


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    describe = commands.add_parser("profile", help="Print the resolved recipe without loading assets")
    _route_args(describe)
    doctor = commands.add_parser("doctor", help="Validate local asset paths and checkpoint SHA256 on CPU")
    _route_args(doctor)
    _asset_args(doctor)
    run = commands.add_parser("run", help="Generate one prompt to MP4")
    _route_args(run)
    _asset_args(run, merge_before_run=True)
    _prompt_args(run, required=True)
    run.add_argument("--text-device", default="cpu", help="Device for Qwen and Gemma text conditioning")
    run.add_argument("--output", type=Path, required=True, help="New output directory")
    run.add_argument("--seed", type=int, default=42)
    merge = commands.add_parser("merge-lora", help="Export a reusable half-resolution checkpoint on CPU")
    merge.add_argument("--assets", type=Path, required=True, help="JSON file mapping asset names to local paths")
    merge.add_argument("--output", type=Path, required=True, help="New local directory for the merged weights")
    merge.add_argument("--keep-student-lora", action="store_true",
                       help="Keep the student adapter separate for the reference W8A8 path")
    prepare = commands.add_parser("prepare-text", help="Encode reusable H3 and/or LTX text caches")
    prepare.add_argument("--assets", type=Path, required=True, help="JSON file mapping asset names to local paths")
    prepare.add_argument("--component", choices=("both", "h3", "ltx"), default="both",
                         help="LTX uses a fixed prompt and its cache can be reused across requests")
    _prompt_args(prepare, required=False)
    prepare.add_argument("--text-device", default="cpu", help="Text encoder device, e.g. cpu, cuda:0, or npu:0")
    prepare.add_argument("--output", type=Path, required=True, help="New directory for text cache files")
    worker = commands.add_parser("worker", help=argparse.SUPPRESS)
    worker.add_argument("phase", choices=("text", "h3", "audio", "ltx"))
    worker.add_argument("request", type=Path)
    return parser


def describe(profile, geometry, backend, devices, *, quantize=None, precompute_adaln=None):
    h3_attention = "dense" if profile.name == "third" else ("VSA v3" if backend == "npu" else "FastVideo CUDA VSA")
    optimizations = resolve_h3_optimizations(profile, backend, devices, quantize=quantize,
                                            precompute_adaln=precompute_adaln)
    return {
        "profile": profile.name, "backend": backend, "devices": devices, "input_frames": geometry.input_frames,
        "output_frames": geometry.output_frames, "fps": FPS, "resolution": [WIDTH, HEIGHT],
        "h3": {"resolution": [WIDTH // profile.scale, HEIGHT // profile.scale], "attention": h3_attention,
               "checkpoint_student_updates": profile.student_updates, "blocks": profile.blocks, "steps": profile.steps,
               "video_sigmas": profile.video_sigmas, "audio_sigmas": profile.audio_sigmas,
               "optimizations": optimizations},
        "ltx": {"steps": 3, "sigmas": LTX_SIGMAS, "taus": SOL_TAUS, "mapper_weight": MAPPER_WEIGHT,
                "predicted_x0_weight": 1 - MAPPER_WEIGHT, "audio": "native H3 decoded audio",
                "audio_frozen": True, "audio_sigma": 0.0},
    }


def inspect_assets(args, profile):
    options = resolve_h3_optimizations(profile, args.backend, getattr(args, "devices", 1),
                                       quantize=getattr(args, "quantize", None))
    paths, hashes, errors = verify_assets(args.assets, profile, args.backend, text_cache=args.h3_text_cache is not None,
                                         fine_cache=args.ltx_text_cache is not None,
                                         half_premerged=getattr(args, "half_premerged", None),
                                         quantize=options["quantize"])
    for key in ("h3_text_cache", "ltx_text_cache"):
        path = getattr(args, key)
        if path is not None and not path.is_file():
            errors.append(f"{key}: file missing {path}")
    for name in ("ffmpeg", "ffprobe"):
        if shutil.which(name) is None:
            errors.append(f"{name}: not found on PATH")
    try:
        import_module("OpenImageIO")
    except (ImportError, OSError) as error:
        errors.append(
            f"OpenImageIO: {error}. Install it in this worker's Python environment with "
            "python -m pip install --no-deps --only-binary=:all: OpenImageIO==3.1.9.0"
        )
    if args.backend == "npu":
        for name in ("vsa_v3", "sol_r5"):
            if name in paths and (name != "vsa_v3" or profile.name == "half"):
                root = paths[name]
                entry = "vsa_kpage_v3.py" if name == "vsa_v3" else "runtime.py"
                if not (root / "python" / entry).is_file() or not list((root / "lib").glob("*.so")):
                    errors.append(f"{name}: build its runtime libraries before running inference")
    return paths, hashes, errors


def _checked_assets(args, profile):
    paths, hashes, errors = inspect_assets(args, profile)
    if errors:
        raise ValueError("Asset check failed\n" + "\n".join(errors))
    return paths, hashes


def _merge_before_run(args, profile, output, *, quantize):
    if profile.name != "half":
        raise ValueError("--merge-lora requires --profile half")
    destination = args.merge_lora.expanduser().absolute()
    resolved = destination.resolve()
    if resolved == output or output in resolved.parents:
        raise ValueError("Choose a merge directory outside the inference output directory")
    if not destination.exists() and not destination.is_symlink():
        from .stage1_weights import export_merged_half

        paths, _ = _checked_assets(args, profile)
        try:
            export_merged_half(paths, destination, merge_student=not quantize)
        except FileExistsError:
            if not destination.is_dir():
                raise
    args.half_premerged = resolved


def start(args, profile, geometry):
    recipe = describe(profile, geometry, args.backend, args.devices, quantize=args.quantize,
                      precompute_adaln=args.precompute_adaln)
    prompt = _read_prompt(args)
    if not 0 <= args.seed < 2**63:
        raise ValueError("Seed must be in [0, 2**63)")
    output = args.output.resolve()
    if output.exists() or args.output.is_symlink():
        raise FileExistsError(f"Inference output directory already exists: {output}")
    if getattr(args, "merge_lora", None) is not None:
        _merge_before_run(args, profile, output, quantize=recipe["h3"]["optimizations"]["quantize"])
    paths, hashes = _checked_assets(args, profile)
    output.mkdir(parents=True, exist_ok=False)
    request = output / "request.json"
    data = {**recipe, "assets": str(args.assets.resolve()),
            "prompt": prompt, "seed": args.seed, "text_device": args.text_device,
            "checked_asset_sha256": hashes}
    if profile.name == "half" and "half_premerged" in paths:
        data["half_premerged"] = str(paths["half_premerged"])
    for name in ("h3_text_cache", "ltx_text_cache"):
        path = getattr(args, name)
        data[name] = str(path.resolve()) if path is not None else None
    write_json(request, data)
    env = dict(os.environ)
    if args.backend == "npu" and args.devices > 1:
        env.update(H3_ASCEND_SEQUENCE_COMM="auto", H3_ASCEND_SEQUENCE_BATCH_MAX_BYTES="2097152",
                   H3_ASCEND_INPUT_EXCHANGE="0", H3_EXPERIMENTAL_PREQKV_TP_FFN_SP="0")
    for phase in ("text", "h3", "audio", "ltx"):
        launcher = [sys.executable]
        if args.devices > 1 and phase in ("h3", "ltx"):
            launcher += ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={args.devices}"]
        subprocess.run([*launcher, "-m", "h3_release", "worker", phase, str(request)], check=True, env=env)
    print(output / "video.mp4")


def merge_lora(args):
    from .stage1_weights import export_merged_half

    assets, _ = read_assets(args.assets)
    output = args.output.expanduser().absolute()
    export_merged_half(assets, output, merge_student=not args.keep_student_lora)
    print(output)


def prepare_text(args):
    assets, _ = read_assets(args.assets)
    encode_h3 = args.component != "ltx"
    encode_ltx = args.component != "h3"
    if encode_h3:
        prompt = _read_prompt(args)
        h3_model = assets.get("h3_text_model")
        if h3_model is None or not h3_model.is_dir():
            raise ValueError("h3_text_model must point to a local directory")
    elif args.prompt is not None or args.prompt_file is not None:
        raise ValueError("--component ltx always uses the fixed prompt. Omit --prompt and --prompt-file.")
    if encode_ltx:
        for name in ("ltx_gemma", "ltx_transformer"):
            path = assets.get(name)
            if path is None or not path.is_file():
                raise ValueError(f"{name} must point to a local file")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if encode_h3:
        from .conditioning import prepare_h3_text

        path = output / "h3_text.pt"
        prepare_h3_text(prompt, assets, None, path, args.text_device)
        print(path)
    if encode_ltx:
        from .ltx_text import prepare_ltx_text

        path = output / "ltx_text.pt"
        prepare_ltx_text(assets, None, path, args.text_device)
        print(path)


def work(request, phase):
    data = json.loads(request.read_text(encoding="utf-8"))
    profile, geometry = validate_route(data["profile"], data["backend"], data["devices"], data["input_frames"])
    optimizations = resolve_h3_optimizations(profile, data["backend"], data["devices"],
                                            **data.get("h3", {}).get("optimizations", {}))
    assets, _ = read_assets(Path(data["assets"]), half_premerged=data.get("half_premerged"))
    output = request.resolve().parent
    h3_text, ltx_text = output / "h3_text.pt", output / "ltx_text.pt"
    h3_latent, h3_audio = output / "h3_latents.pt", output / "h3_audio.pt"
    if phase == "text":
        from .conditioning import prepare_h3_text
        from .ltx_text import prepare_ltx_text

        prepare_h3_text(data["prompt"], assets, data["h3_text_cache"], h3_text, data["text_device"])
        source = data["ltx_text_cache"] or assets.get("ltx_text_cache")
        prepare_ltx_text(assets, source, ltx_text, data["text_device"])
        return
    from .runtime import accelerator
    import torch

    count = 1 if phase == "audio" else data["devices"]
    with accelerator(data["backend"], count) as (device, rank), torch.inference_mode():
        if phase == "h3":
            from .stage1 import generate

            generate(profile, geometry, assets, h3_text, output, data["seed"], device, rank, count, **optimizations)
        elif phase == "audio":
            from .h3_audio import decode_h3_audio

            decode_h3_audio(assets["h3_audio_vae"], h3_latent, h3_audio, geometry, device)
        else:
            from .stage2 import refine

            refine(profile, geometry, assets, h3_latent, h3_audio, ltx_text, output, data["seed"], device, rank, count)


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "worker":
            work(args.request, args.phase)
            return 0
        if args.command == "prepare-text":
            prepare_text(args)
            return 0
        if args.command == "merge-lora":
            merge_lora(args)
            return 0
        profile, geometry = validate_route(args.profile, args.backend, args.devices, args.frames)
        if args.command == "profile":
            print(json.dumps(describe(profile, geometry, args.backend, args.devices, quantize=args.quantize,
                                      precompute_adaln=args.precompute_adaln), indent=2))
        elif args.command == "doctor":
            optimizations = resolve_h3_optimizations(profile, args.backend, args.devices, quantize=args.quantize,
                                                     precompute_adaln=args.precompute_adaln)
            _, hashes, errors = inspect_assets(args, profile)
            print(json.dumps({"passed": not errors, "checked_sha256": hashes, "errors": errors,
                              "h3_optimizations": optimizations}, indent=2))
            return int(bool(errors))
        else:
            start(args, profile, geometry)
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")
    return 0

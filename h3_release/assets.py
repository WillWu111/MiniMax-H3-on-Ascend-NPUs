"""Resolve model files and kernel source trees from a user-owned manifest."""

import hashlib
import json
import os
from pathlib import Path

from .merge_lora import PREMERGED_RECEIPT, read_premerged_manifest


CHECKPOINT_SHA256 = {
    "third_fm": "ef40c3917a1313be85f30993324710d5c78fb14480dc2fce9061d80af259a5a4",
    "third_student": "95c95a204a9c0984eb688df05b21ca92bfe3ff4f3cef91c847157c1c8693987e",
    "half_student": "5746d163490c249551f81cd4b586616414587a20ed6928069209e1e752e5a147",
    "fasth3": "42dc502a2078f166c396a1fa75f29728d1844363652d345d5ef3e2b444ed6470",
}
COMMON = ("h3_audio_vae", "sana_runtime", "h3_upscaler_python",
          "h3_upscaler", "mapper", "ltx_transformer", "ltx_lora", "ltx_video_vae", "ltx_audio_vae")
DIRECTORIES = {"h3_transformer", "half_premerged", "h3_audio_vae", "sana_runtime", "mapper",
               "h3_text_model", "vsa_v3", "sol_r5", "sol_cuda"}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_assets(manifest, *, half_premerged=None):
    raw = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema") != 1 or not isinstance(raw.get("paths"), dict):
        raise ValueError("Expected an asset manifest with schema 1 and a paths object")
    paths = {
        name: (manifest.resolve().parent / Path(os.path.expandvars(path)).expanduser()).resolve()
        for name, path in raw["paths"].items()
        if isinstance(path, str) and path.strip()
    }
    if half_premerged is not None:
        paths["half_premerged"] = Path(half_premerged).expanduser().resolve()
    return paths, raw.get("sha256", {})


def verify_assets(manifest, profile, backend, *, text_cache=False, fine_cache=False, verify_sha=True,
                  half_premerged=None, quantize=False):
    paths, hashes = read_assets(manifest, half_premerged=half_premerged)
    if not isinstance(hashes, dict):
        raise ValueError("sha256 must map asset keys to hexadecimal digests")
    if half_premerged is not None and profile.name != "half":
        raise ValueError("--half-premerged requires --profile half")
    errors, identities = [], {}
    required = set(COMMON)
    if profile.name == "third":
        required.update(("h3_transformer", "third_fm", "third_student"))
    elif "half_premerged" in paths:
        export = paths["half_premerged"]
        try:
            folded = read_premerged_manifest(export)["student_merged"]
        except ValueError as error:
            errors.append(f"half_premerged: {error}")
        else:
            if not folded:
                required.add("half_student")
            elif quantize:
                errors.append("H3 W8A8 needs the separate student adapter. Use a FastH3-only export or --no-quantize.")
            if verify_sha:
                identities["half_premerged"] = sha256(export / PREMERGED_RECEIPT)
    else:
        required.update(("h3_transformer", "fasth3", "half_student"))
    if not text_cache:
        required.add("h3_text_model")
    if not fine_cache:
        required.add("ltx_text_cache" if "ltx_text_cache" in paths else "ltx_gemma")
    if backend == "npu":
        required.add("sol_r5")
        if profile.name == "half":
            required.add("vsa_v3")
    else:
        required.add("sol_cuda")
    for name in sorted(required):
        path = paths.get(name)
        if path is None:
            errors.append(f"{name}: missing from manifest")
            continue
        is_dir = name in DIRECTORIES
        if not (path.is_dir() if is_dir else path.is_file()):
            errors.append(f"{name}: missing {'directory' if is_dir else 'file'} {path}")
            continue
        wanted = CHECKPOINT_SHA256.get(name, hashes.get(name))
        if wanted and not is_dir and verify_sha:
            actual = sha256(path)
            if actual != wanted:
                errors.append(f"{name}: SHA256 mismatch ({actual})")
            else:
                identities[name] = actual
    return paths, identities, errors

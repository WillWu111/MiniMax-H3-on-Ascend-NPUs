"""Frozen inference recipes shared by the CUDA and Ascend front ends."""

from dataclasses import dataclass


WIDTH, HEIGHT, FPS, AUDIO_RATE = 1344, 768, 24, 32000
LTX_SIGMAS = (0.909375, 0.725, 0.421875, 0.0)
SOL_TAUS = (1.0, 1.25, 1.5)
MAPPER_WEIGHT = 0.4
SUPPORTED_DEVICE_COUNTS = (1, 2, 4, 8)


@dataclass(frozen=True)
class Profile:
    name: str
    scale: int
    blocks: int
    student_updates: int
    video_sigmas: tuple[float, ...]
    audio_sigmas: tuple[float, ...]

    @property
    def steps(self) -> int:
        return len(self.video_sigmas) - 1


def shifted(raw, shift):
    return tuple(shift * (v / 1000) / (1 + (shift - 1) * (v / 1000)) for v in raw)


HALF_RUNGS = (999, 749, 500, 250, 0)
PROFILES = {
    "third": Profile("third", 3, 40, 200, (1.0, 0.8, 0.0), (1.0, 6 / 7, 0.0)),
    "half": Profile("half", 2, 50, 50, shifted(HALF_RUNGS, 12), shifted(HALF_RUNGS, 3)),
}


@dataclass(frozen=True)
class Geometry:
    input_frames: int
    output_frames: int
    h3_time: int
    h3_audio: int
    mapper_time: int
    ltx_time: int

    def video_shape(self, profile):
        return (1, 24, self.h3_time, HEIGHT // (16 * profile.scale), WIDTH // (16 * profile.scale))


GEOMETRIES = {124: Geometry(124, 121, 37, 207, 17, 16), 345: Geometry(345, 345, 102, 575, 44, 44)}


def validate_route(profile, backend, devices, frames):
    if profile not in PROFILES or backend not in ("npu", "cuda"):
        raise ValueError("Choose a supported profile and backend")
    if frames not in GEOMETRIES or (profile == "third" and frames != 124):
        raise ValueError("The third recipe is scoped to 124 input frames. Half supports 124 and 345.")
    if devices not in SUPPORTED_DEVICE_COUNTS or (profile == "third" and devices != 1):
        raise ValueError("Use one device for third, and one, two, four, or eight for half.")
    return PROFILES[profile], GEOMETRIES[frames]


def resolve_h3_optimizations(profile, backend, devices, *, quantize=None, precompute_adaln=None):
    """Resolve W8A8 placement and the fixed-schedule AdaLN cache independently."""
    settings = {"quantize": quantize, "precompute_adaln": precompute_adaln}
    for name, value in settings.items():
        if value is not None and type(value) is not bool:
            option = "--" + name.replace("_", "-")
            raise ValueError(f"{option} must be a boolean")
    supports_quantize = profile.name == "half" and backend == "npu"
    if quantize and not supports_quantize:
        raise ValueError("--quantize requires --profile half --backend npu")
    return {
        "quantize": supports_quantize and devices > 1 if quantize is None else quantize,
        "precompute_adaln": True if precompute_adaln is None else precompute_adaln,
    }

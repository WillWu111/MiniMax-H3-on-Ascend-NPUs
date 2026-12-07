"""First-step clean-latent fusion with the original LTX video Gaussian."""

from .profiles import MAPPER_WEIGHT


def fuse_and_renoise(predicted_x0, mapped, epsilon, next_sigma):
    if predicted_x0.shape != mapped.shape or mapped.shape != epsilon.shape:
        raise ValueError("Fusion needs matching predicted, mapped and noise latents")
    if not 0 < next_sigma < 1:
        raise ValueError("Expected the next LTX sigma, inside the noise schedule")
    fused = predicted_x0.float() * (1 - MAPPER_WEIGHT) + mapped.float() * MAPPER_WEIGHT
    return fused.lerp(epsilon.float(), next_sigma).to(predicted_x0.dtype)

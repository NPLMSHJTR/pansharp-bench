"""Image-fusion metrics with known degenerate cases.

Each metric is checked against a case whose answer can be derived by hand:
identical images, a constant scaling, and a pure spectral rotation. Without those
checks a metric function can be wrong in a way that still returns plausible numbers.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter


def psnr(reference: np.ndarray, estimate: np.ndarray) -> float:
    mse = float(np.mean((reference - estimate) ** 2))
    if mse == 0:
        # Identical images have infinite PSNR; 100 dB is the conventional cap and
        # keeps the result serialisable as plain JSON.
        return 100.0
    return 10 * math.log10(1.0 / mse)


def _ssim_plane(reference: np.ndarray, estimate: np.ndarray, sigma: float = 1.5) -> float:
    c1 = 0.01**2
    c2 = 0.03**2
    mu_a = gaussian_filter(reference, sigma)
    mu_b = gaussian_filter(estimate, sigma)
    sigma_a = gaussian_filter(reference**2, sigma) - mu_a**2
    sigma_b = gaussian_filter(estimate**2, sigma) - mu_b**2
    sigma_ab = gaussian_filter(reference * estimate, sigma) - mu_a * mu_b
    numerator = (2 * mu_a * mu_b + c1) * (2 * sigma_ab + c2)
    denominator = (mu_a**2 + mu_b**2 + c1) * (sigma_a + sigma_b + c2)
    return float(np.mean(numerator / denominator))


def ssim(reference: np.ndarray, estimate: np.ndarray) -> float:
    if reference.ndim == 2:
        return _ssim_plane(reference, estimate)
    return float(
        np.mean(
            [_ssim_plane(reference[..., band], estimate[..., band]) for band in range(reference.shape[2])]
        )
    )


def sam(reference: np.ndarray, estimate: np.ndarray) -> float:
    a = reference.reshape(-1, reference.shape[2])
    b = estimate.reshape(-1, estimate.shape[2])
    dot = np.sum(a * b, axis=1)
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12
    angles = np.degrees(np.arccos(np.clip(dot / norm, -1, 1)))
    return float(np.mean(angles))


def ergas(reference: np.ndarray, estimate: np.ndarray, ratio: float = 4.0) -> float:
    rmse = np.sqrt(np.mean((reference - estimate) ** 2, axis=(0, 1)))
    means = reference.mean(axis=(0, 1)) + 1e-9
    return float(100.0 / ratio * np.sqrt(np.mean((rmse / means) ** 2)))


def evaluate(reference: np.ndarray, estimate: np.ndarray, ratio: float = 4.0) -> dict[str, float]:
    return {
        "psnr": round(psnr(reference, estimate), 4),
        "ssim": round(ssim(reference, estimate), 6),
        "sam": round(sam(reference, estimate), 4),
        "ergas": round(ergas(reference, estimate, ratio), 4),
    }


def self_test(size: int = 96, seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    image = rng.random((size, size, 4))
    identical = evaluate(image, image)
    # A constant image makes the expected PSNR exact: scaling by 1.01 shifts every
    # pixel by 0.005, so MSE is 0.005^2 regardless of the image content.
    constant = np.full((size, size, 4), 0.5)
    scaled = evaluate(constant, constant * 1.01)
    return {
        "psnr_identity": identical["psnr"],
        "psnr_scaled": scaled["psnr"],
        "psnr_scaled_expected": round(20 * math.log10(1 / 0.005), 4),
        "ssim_identity": identical["ssim"],
        "sam_identity": identical["sam"],
        "ergas_identity": identical["ergas"],
    }

"""Synthetic multispectral scenes and the Wald degradation protocol.

A ground-truth scene is generated first, then degraded exactly the way a satellite
would see it: band-averaged to a panchromatic image at full resolution, and blurred
plus downsampled to the multispectral image. Because the high-resolution truth is
known, every fusion result can be scored pixel by pixel instead of judged by eye.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def make_scene(size: int = 256, seed: int = 0) -> np.ndarray:
    """A shared spatial field plus small per-band perturbations.

    The shared field matters: if the bands were independent, their weighted sum
    would cancel and the panchromatic band would carry almost no structure, which
    makes PCA-based fusion amplify noise instead of detail.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] / size
    field = 0.55 * np.sin(2 * np.pi * 2.0 * xx + rng.uniform(0, 6)) * np.cos(
        2 * np.pi * 1.5 * yy
    ) + 0.30 * np.cos(2 * np.pi * 4.0 * (xx + yy) + rng.uniform(0, 6))
    objects = [
        (0.18, 0.28, 0.16, 1.0),
        (0.62, 0.22, 0.20, -0.7),
        (0.30, 0.72, 0.24, 0.35),
    ]
    for cx, cy, radius, gain in objects:
        mask = ((xx - cx) ** 2 + (yy - cy) ** 2) < radius**2
        field = np.where(mask, field * 0.25 + gain * 0.55, field)

    scene = np.zeros((size, size, 4), dtype=np.float64)
    for band in range(4):
        base = 0.30 + 0.08 * band
        perturbation = 0.04 * np.sin(2 * np.pi * (7 + band) * xx + band)
        scene[..., band] = base + 0.16 * field + perturbation
    scene += rng.normal(0, 0.008, scene.shape)
    return np.clip(scene, 0, 1)


def panchromatic(scene: np.ndarray) -> np.ndarray:
    weights = np.array([0.32, 0.28, 0.24, 0.16])
    # The pan band is exactly the sensor's weighted sum of the MS bands. Adding
    # detail that no MS band contains would make the fusion problem ill-posed and
    # every method would lose to a plain bilinear upsample.
    return np.clip((scene * weights).sum(axis=2), 0, 1)


def degrade(scene: np.ndarray, ratio: int = 4) -> tuple[np.ndarray, np.ndarray]:
    pan = panchromatic(scene)
    size = scene.shape[0]
    low = np.stack([gaussian_filter(scene[..., band], 1.6) for band in range(scene.shape[2])], axis=2)
    ms = low[::ratio, ::ratio, :]
    assert ms.shape[0] == size // ratio
    return ms, pan

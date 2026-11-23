"""Seven classical pansharpening methods behind one interface.

Each function takes the low-resolution multispectral cube and the full-resolution
panchromatic band, and returns a full-resolution cube. No method is allowed to see
the ground truth; that is only used for scoring.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, zoom


def upsample(ms: np.ndarray, size: int) -> np.ndarray:
    factors = (size / ms.shape[0], size / ms.shape[1], 1)
    return zoom(ms, factors, order=1)


def _match_stats(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    spread = reference.std() + 1e-6
    return (values - values.mean()) / (values.std() + 1e-6) * spread + reference.mean()


def _ratio_inject(ms: np.ndarray, pan: np.ndarray) -> np.ndarray:
    intensity = ms.mean(axis=2, keepdims=True) + 1e-6
    return ms * (pan[..., None] / intensity)


def ihs(ms: np.ndarray, pan: np.ndarray) -> np.ndarray:
    full = upsample(ms, pan.shape[0]).copy()
    intensity = full[..., :3].mean(axis=2)
    matched = _match_stats(pan, intensity)
    full[..., :3] = full[..., :3] + (matched - intensity)[..., None]
    full[..., 3] = full[..., 3] + (matched - intensity)
    return np.clip(full, 0, 1)


def brovey(ms: np.ndarray, pan: np.ndarray) -> np.ndarray:
    return np.clip(_ratio_inject(upsample(ms, pan.shape[0]), pan), 0, 1)


def pca(ms: np.ndarray, pan: np.ndarray) -> np.ndarray:
    full = upsample(ms, pan.shape[0])
    flat = full.reshape(-1, full.shape[2])
    centered = flat - flat.mean(axis=0)
    _, _, components = np.linalg.svd(centered, full_matrices=False)
    projected = centered @ components.T
    target = pan.reshape(-1).copy()
    # SVD sign is arbitrary: if PC1 came out anti-correlated with the pan band,
    # substituting without flipping the sign inverts the dominant component.
    if np.corrcoef(target, projected[:, 0])[0, 1] < 0:
        target = -target
    projected[:, 0] = _match_stats(target, projected[:, 0])
    restored = projected @ components + flat.mean(axis=0)
    return np.clip(restored.reshape(full.shape), 0, 1)


def hpf(ms: np.ndarray, pan: np.ndarray) -> np.ndarray:
    full = upsample(ms, pan.shape[0])
    detail = pan - gaussian_filter(pan, 2.0)
    return np.clip(full + detail[..., None] * 0.6, 0, 1)


def hpm(ms: np.ndarray, pan: np.ndarray) -> np.ndarray:
    full = upsample(ms, pan.shape[0])
    low = gaussian_filter(pan, 2.0)
    return np.clip(full * (pan / (low + 1e-6))[..., None], 0, 1)


def _atrous(img: np.ndarray, levels: int = 3) -> list[np.ndarray]:
    """Approximate an a-trous decomposition with widening Gaussian scales."""
    blurred = [gaussian_filter(img, sigma) for sigma in (1.0, 2.0, 4.0)][:levels]
    details = [img - blurred[0]]
    details.extend(blurred[index] - blurred[index + 1] for index in range(len(blurred) - 1))
    return details


def atw(ms: np.ndarray, pan: np.ndarray) -> np.ndarray:
    full = upsample(ms, pan.shape[0])
    details = _atrous(pan)
    injection = np.sum(np.stack(details), axis=0) / max(1, len(details))
    return np.clip(full + injection[..., None] * 0.8, 0, 1)


def mraim(ms: np.ndarray, pan: np.ndarray) -> np.ndarray:
    full = upsample(ms, pan.shape[0])
    intensity_low = gaussian_filter(full.mean(axis=2), 2.0)
    injection = pan - intensity_low
    return np.clip(full + injection[..., None], 0, 1)


METHODS = {
    "IHS": ihs,
    "Brovey": brovey,
    "PCA": pca,
    "HPF": hpf,
    "HPM": hpm,
    "ATW": atw,
    "MRAIM": mraim,
}

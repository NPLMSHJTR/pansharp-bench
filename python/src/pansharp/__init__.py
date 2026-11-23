"""pansharp-bench: seven pansharpening methods scored against synthetic truth."""

from __future__ import annotations

__version__ = "0.1.0"

from .fuse import METHODS, brovey, hpf, hpm, ihs, mraim, pca, upsample  # noqa: E402
from .metrics import ergas, psnr, sam, ssim  # noqa: E402

__all__ = [
    "__version__",
    "METHODS",
    "brovey",
    "ergas",
    "hpf",
    "hpm",
    "ihs",
    "mraim",
    "pca",
    "psnr",
    "sam",
    "ssim",
    "upsample",
]

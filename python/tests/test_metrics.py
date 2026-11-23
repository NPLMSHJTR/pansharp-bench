"""Metric sanity tests with hand-computable answers."""

from __future__ import annotations

import math
import unittest

import numpy as np

from pansharp.metrics import ergas, psnr, sam, ssim


class MetricTests(unittest.TestCase):
    def test_psnr_of_scaled_image_matches_theory(self) -> None:
        # A constant image makes the expected value exact: 1.01 × 0.5 shifts every
        # pixel by 0.005, so the MSE is 0.005² and PSNR is 20·log10(1/0.005).
        image = np.full((16, 16, 4), 0.5)
        self.assertAlmostEqual(psnr(image, image * 1.01), 20 * math.log10(1 / 0.005), places=3)

    def test_ssim_is_one_for_identical(self) -> None:
        rng = np.random.default_rng(2)
        image = rng.random((24, 24, 3))
        self.assertGreater(ssim(image, image), 0.9999)

    def test_sam_is_zero_for_identical(self) -> None:
        rng = np.random.default_rng(3)
        image = rng.random((12, 12, 4)) + 0.1
        self.assertLess(sam(image, image), 1e-3)

    def test_ergas_is_zero_for_identical(self) -> None:
        rng = np.random.default_rng(4)
        image = rng.random((12, 12, 4)) + 0.1
        self.assertLess(ergas(image, image), 1e-9)


if __name__ == "__main__":
    unittest.main()

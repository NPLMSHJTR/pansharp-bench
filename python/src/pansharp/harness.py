"""Run the benchmark: three synthetic scenes, eight estimators, four metrics."""

from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .fuse import METHODS, upsample
from .metrics import evaluate, self_test
from .scene import degrade, make_scene


def _save_rgb(cube: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = np.clip(cube[..., :3], 0, 1)
    Image.fromarray((rgb * 255).astype(np.uint8)).save(path)


def run(workdir: Path, seeds: tuple[int, ...] = (1, 2, 3), size: int = 256) -> dict[str, Any]:
    media = workdir / "media"
    checks = self_test()
    per_method: dict[str, list[dict[str, float]]] = {}
    timings: dict[str, list[float]] = {}

    for index, seed in enumerate(seeds):
        scene = make_scene(size=size, seed=seed)
        ms, pan = degrade(scene)
        estimates = {"Bilinear": upsample(ms, size)}
        for name, method in METHODS.items():
            started = time.perf_counter()
            estimates[name] = method(ms, pan)
            timings.setdefault(name, []).append((time.perf_counter() - started) * 1000)
        for name, estimate in estimates.items():
            values = evaluate(scene, estimate)
            per_method.setdefault(name, []).append(values)
        if index == 0:
            _save_rgb(scene, media / "truth.png")
            for name, estimate in estimates.items():
                _save_rgb(estimate, media / f"{name.lower()}.png")
            _save_rgb(np.repeat(np.repeat(ms, 4, axis=0), 4, axis=1), media / "input-ms.png")

    rows: list[dict[str, Any]] = []
    for method_name, method_rows in per_method.items():
        psnr_values = [item["psnr"] for item in method_rows]
        rows.append(
            {
                "method": method_name,
                "psnr": round(statistics.mean(psnr_values), 4),
                "psnr_std": round(statistics.pstdev(psnr_values), 4),
                "ssim": round(statistics.mean(item["ssim"] for item in method_rows), 6),
                "sam": round(statistics.mean(item["sam"] for item in method_rows), 4),
                "ergas": round(statistics.mean(item["ergas"] for item in method_rows), 4),
                "ms": round(statistics.mean(timings.get(method_name, [0.0])), 2),
            }
        )
    rows.sort(key=lambda item: float(item["psnr"]), reverse=True)

    return {
        "size": size,
        "seeds": list(seeds),
        "self_test": checks,
        "rows": rows,
        "images": {
            "Ground truth": "media/truth.png",
            "Low-resolution MS (upsampled)": "media/input-ms.png",
        },
        "checks": {
            "psnr_scaling_matches_theory": abs(checks["psnr_scaled"] - checks["psnr_scaled_expected"]) < 0.01,
            "identity_is_perfect": checks["ssim_identity"] > 0.9999
            and checks["sam_identity"] < 1e-3
            and checks["ergas_identity"] < 1e-9,
        },
    }


def write_report(result: dict[str, Any], workdir: Path) -> Path:
    lines = [
        "# pansharp-bench report",
        "",
        f"- scene size: {result['size']}×{result['size']} × 4 bands",
        f"- seeds: {', '.join(map(str, result['seeds']))}",
        "",
        "| method | PSNR (dB) | SSIM | SAM (°) | ERGAS | ms |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in result["rows"]:
        lines.append(
            f"| {row['method']} | {row['psnr']:.2f} ± {row['psnr_std']:.2f} | "
            f"{row['ssim']:.4f} | {row['sam']:.2f} | {row['ergas']:.2f} | {row['ms']:.0f} |"
        )
    lines.extend(
        [
            "",
            "## Metric self-checks",
            "",
            f"- identity SSIM: {result['self_test']['ssim_identity']:.6f}",
            f"- 1% scaling PSNR: {result['self_test']['psnr_scaled']:.2f} dB "
            f"(theory {result['self_test']['psnr_scaled_expected']:.2f} dB)",
            f"- identity SAM: {result['self_test']['sam_identity']:.2e}°",
        ]
    )
    path = workdir / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path

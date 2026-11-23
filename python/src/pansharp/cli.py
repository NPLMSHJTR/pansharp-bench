"""Command-line interface for pansharp-bench."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import __version__
from .harness import run, write_report

ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pansharp", description="Benchmark seven pansharpening methods on synthetic truth."
    )
    parser.add_argument("--version", action="version", version=f"pansharp-bench {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_cmd = subparsers.add_parser("run", help="generate scenes, fuse, score, and render")
    run_cmd.add_argument("--size", type=int, default=256)
    run_cmd.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    run_cmd.add_argument("--workdir", default="pansharp-run")
    args = parser.parse_args(argv)
    if args.command != "run":
        parser.print_help()
        return 2
    workdir = Path(args.workdir)
    result = run(workdir, seeds=tuple(args.seeds), size=args.size)
    (workdir / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    report = write_report(result, workdir)
    gallery = workdir / "gallery.html"
    subprocess.run(
        [
            "node",
            "--experimental-strip-types",
            str(ROOT / "src" / "report.ts"),
            "--result",
            str(workdir / "results.json"),
            "--out",
            str(gallery),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    print(f"pansharp-bench {__version__}  {args.size}x{args.size}  {len(args.seeds)} seeds")
    for row in result["rows"]:
        print(
            f"  {row['method']:<9} PSNR {row['psnr']:>6.2f}  SSIM {row['ssim']:.4f}  "
            f"SAM {row['sam']:>5.2f}  ERGAS {row['ergas']:>5.2f}"
        )
    print(f"self-checks: {result['checks']}")
    print(f"report: {report}")
    ok = all(result["checks"].values())
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())

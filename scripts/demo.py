#!/usr/bin/env python3
"""Run pansharp-bench: three scenes, eight estimators, four metrics."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "python" / "src")
    command = [sys.executable, "-m", "pansharp", "run", "--workdir", "pansharp-run"]
    subprocess.run(command, cwd=ROOT, check=True, env=env)
    print(f"gallery: {ROOT / 'pansharp-run' / 'gallery.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

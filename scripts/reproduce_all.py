"""Run every experiment in order with this project's virtual-environment Python.

Usage (from any directory, inside the project venv):
    .\\.venv\\Scripts\\python.exe .\\scripts\\reproduce_all.py

First run downloads GPT-2 Small into the project-local .cache (about 550 MB).
"""

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = [
    "00_load_gpt2_smoke.py",
    "01_bridge_hf_parity.py",
    "02_find_induction_heads.py",
    "03_ablate_induction_heads.py",
    "04_make_figures.py",
]


def main():
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    started = time.time()
    for name in EXPERIMENTS:
        script = ROOT / "experiments" / name
        print("\n" + "=" * 72, flush=True)
        print("RUN", name, flush=True)
        print("=" * 72, flush=True)
        subprocess.run([sys.executable, str(script)], cwd=str(ROOT), env=env, check=True)
    print(f"\nAll experiments finished in {time.time() - started:.1f}s.")
    print("Figures: docs/figures/ ; generated raw outputs: outputs/")


if __name__ == "__main__":
    main()

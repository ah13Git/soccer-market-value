"""Single entry point: reproduces every result in the README.

    python run_all.py           # full run
    python run_all.py --quick   # big-5 leagues, seasons 2019+, small grids (a few minutes)
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import ablation  # noqa: E402
import build_features  # noqa: E402
import download_data  # noqa: E402
import eda  # noqa: E402
import evaluate  # noqa: E402
import train  # noqa: E402


def step(title, fn, *args):
    print(f"\n=== {title} ===")
    t = time.time()
    fn(*args)
    print(f"  ({time.time() - t:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="reduced configuration that runs in a few minutes")
    ap.add_argument("--skip-download", action="store_true", help="use files already in data/raw/")
    q = ap.parse_args()

    if not q.skip_download:
        step("1/6 Download data", download_data.main)
    step("2/6 Build features", build_features.main, q.quick)
    step("3/6 Data understanding", eda.main, q.quick)
    step("4/6 Train and compare models", train.main, q.quick)
    step("5/6 Analyse results", evaluate.main, q.quick)
    step("6/6 Feature comparison", ablation.main, q.quick)
    print("\nDone. Outputs are in results/.")

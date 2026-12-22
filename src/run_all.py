from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import CATEGORIES  # noqa: E402
from train import MODES, run_experiment  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=None, help="по умолчанию: 30 (sup) / 60 (ae)")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--force", action="store_true", help="пересчитать даже если есть результаты")
    a = ap.parse_args()

    failed = []
    for cat in a.categories:
        for mode in a.modes:
            if not a.force and (Path(a.out) / mode / cat / "metrics_eval.json").exists():
                print(f"пропуск {mode}/{cat} (уже есть)")
                continue
            try:
                run_experiment(a.data_root, cat, mode, a.out, a.size, a.epochs, a.bs,
                               seed=a.seed, workers=a.workers)
            except Exception:
                traceback.print_exc()
                failed.append((mode, cat))
    if failed:
        print("Не удались:", failed)


if __name__ == "__main__":
    main()

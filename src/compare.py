from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRICS = ["image_auroc", "pixel_auroc", "iou", "dice", "precision", "recall"]
NAMES = {
    "sup_pretrained": "U-Net R34 (ImageNet)",
    "sup_scratch": "U-Net R34 (scratch)",
    "sup_synth": "U-Net R34 (синтетика)",
    "ae": "Автоэнкодер (eval-половина)",
    "ae_full": "Автоэнкодер (полный тест)",
}


def load(out: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(out.glob("*/*/metrics_*.json")):
        r = json.loads(f.read_text())
        r["experiment"] = "ae_full" if (r["mode"] == "ae" and r["split"] == "full") else r["mode"]
        rows.append(r)
    if not rows:
        raise SystemExit(f"В {out} нет metrics_*.json")
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    out = Path(a.out)
    rep = out / "report"
    rep.mkdir(exist_ok=True)

    df = load(out)
    df["модель"] = df["experiment"].map(NAMES)
    df.to_csv(rep / "all_results.csv", index=False)

    md = ["# Результаты экспериментов\n"]
    mean = df.groupby("модель")[METRICS + ["dice_per_image_mean"]].mean().round(4)
    mean.to_csv(rep / "mean_by_model.csv")
    md += ["## Среднее по категориям\n", mean.to_markdown(), "\n"]

    for m in METRICS:
        pv = df.pivot_table(index="category", columns="модель", values=m).round(3)
        pv.loc["СРЕДНЕЕ"] = pv.mean().round(3)
        pv.to_csv(rep / f"by_category_{m}.csv")
        md += [f"## {m}\n", pv.to_markdown(), "\n"]

        fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(pv)), 4.5))
        pv.drop(index="СРЕДНЕЕ").plot.bar(ax=ax, width=0.85)
        ax.set_ylabel(m)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("")
        ax.legend(fontsize=7, ncol=2)
        ax.set_title(m)
        fig.tight_layout()
        fig.savefig(rep / f"bar_{m}.png", dpi=120)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    mean[METRICS].T.plot.bar(ax=ax, width=0.85)
    ax.set_ylim(0, 1.02)
    ax.set_title("Среднее по категориям")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(rep / "summary_mean.png", dpi=120)
    plt.close(fig)

    pts = []
    for f in sorted(out.glob("*/*/per_image_eval.csv")):
        d = pd.read_csv(f)
        d = d[d["label"] == 1]
        d["experiment"] = f.parts[-3]
        pts.append(d)
    if pts:
        pdf = pd.concat(pts)
        fig, axes = plt.subplots(1, pdf["experiment"].nunique(), figsize=(4 * pdf["experiment"].nunique(), 4),
                                 squeeze=False)
        for ax, (exp, g) in zip(axes[0], pdf.groupby("experiment")):
            ax.scatter(g["true_area"] * 100, g["pred_area"] * 100, s=6, alpha=0.5)
            lim = max(g["true_area"].max(), g["pred_area"].max()) * 100 * 1.05
            ax.plot([0, lim], [0, lim], "r--", lw=1)
            ax.set_xscale("symlog", linthresh=0.1)
            ax.set_yscale("symlog", linthresh=0.1)
            ax.set_xlabel("истинная площадь дефекта, %")
            ax.set_ylabel("предсказанная, %")
            ax.set_title(NAMES.get(exp, exp), fontsize=9)
        fig.tight_layout()
        fig.savefig(rep / "defect_area_estimation.png", dpi=120)
        plt.close(fig)

    (rep / "results.md").write_text("\n".join(md), encoding="utf-8")
    print(mean.to_string())
    print(f"\nОтчёт сохранён в {rep}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import CATEGORIES, DefectDataset, build_split
from engine import predict, train_autoencoder, train_supervised
from metrics import evaluate_maps, image_scores
from models import build_model
from visualize import save_examples

MODES = ["sup_pretrained", "sup_scratch", "sup_synth", "ae"]


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def run_experiment(data_root, category, mode, out_root="outputs", size=256, epochs=None,
                   bs=16, lr=None, seed=42, workers=2, device=None, log=print):
    assert mode in MODES and category in CATEGORIES + ["fake"], (mode, category)
    set_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(out_root) / mode / category
    out.mkdir(parents=True, exist_ok=True)
    kind = "ae" if mode == "ae" else "sup"
    epochs = epochs or (60 if kind == "ae" else 30)
    lr = lr or (1e-3 if kind == "ae" else 3e-4)
    log(f"=== {mode} / {category} | device={device} epochs={epochs} lr={lr} ===")

    split = build_split(data_root, category, seed=seed)
    model = build_model(kind, pretrained=(mode != "sup_scratch"))

    if mode in ("sup_pretrained", "sup_scratch"):
        ds = DefectDataset(split["sup_train"], size, augment=True, seed=seed)
        train_supervised(model, ds, epochs, lr, device, bs, workers, log)
    elif mode == "sup_synth":
        # только бездефектные изображения; дефекты синтезируются "на лету" (p=0.5)
        ds = DefectDataset(split["ae_train"], size, augment=True, synth_prob=0.5, seed=seed)
        train_supervised(model, ds, epochs, lr, device, bs, workers, log)
    else:
        ds = DefectDataset(split["ae_train"], size, augment=True, seed=seed)
        train_autoencoder(model, ds, epochs, lr, device, bs, workers, log)

    if kind == "sup":
        thr_pix, thr_img = 0.5, 0.5
    else:
        # калибровка по отложенным бездефектным изображениям из train/good
        cal = predict(model, kind, DefectDataset(split["calib"], size), device, bs, workers)
        thr_pix = float(np.quantile(cal["maps"], 0.995))
        thr_img = float(np.quantile(image_scores(cal["maps"]), 0.95))
        log(f"пороги по калибровке: pixel={thr_pix:.5f} image={thr_img:.5f}")

    torch.save({"state_dict": model.state_dict(), "mode": mode, "kind": kind, "size": size,
                "category": category, "thr_pix": thr_pix, "thr_img": thr_img}, out / "model.pt")

    evals = {"eval": split["sup_eval"]}
    if kind == "ae":
        evals["full"] = split["full_test"]
    for name, samples in evals.items():
        pr = predict(model, kind, DefectDataset(samples, size), device, bs, workers)
        res = evaluate_maps(pr["maps"], pr["masks"], pr["labels"], thr_pix, thr_img)
        res.update({"mode": mode, "category": category, "split": name, "epochs": epochs})
        _dump(out / f"metrics_{name}.json", res)
        log(f"[{name}] img-AUROC={res['image_auroc']:.3f} pix-AUROC={res['pixel_auroc']:.3f} "
            f"IoU={res['iou']:.3f} Dice={res['dice']:.3f} P={res['precision']:.3f} R={res['recall']:.3f}")
        scores = image_scores(pr["maps"])
        rows = pd.DataFrame({
            "image": [s["image"] for s in samples], "defect": [s["defect"] for s in samples],
            "label": pr["labels"], "score": scores, "pred_label": (scores >= thr_img).astype(int),
            "true_area": (pr["masks"] > 0).reshape(len(scores), -1).mean(1),
            "pred_area": (pr["maps"] >= thr_pix).reshape(len(scores), -1).mean(1),
        })
        rows.to_csv(out / f"per_image_{name}.csv", index=False)
        save_examples(out / f"examples_{name}.png", pr["images"], pr["maps"], pr["masks"],
                      pr["labels"], thr_pix, title=f"{mode} / {category} / {name}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True, help="папка с категориями MVTec AD")
    ap.add_argument("--category", required=True, choices=CATEGORIES + ["fake"])
    ap.add_argument("--mode", required=True, choices=MODES)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    run_experiment(a.data_root, a.category, a.mode, a.out, a.size, a.epochs, a.bs, a.lr,
                   a.seed, a.workers)


if __name__ == "__main__":
    main()

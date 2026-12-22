from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

EPS = 1e-8


def _auc(y, s) -> float:
    y = np.asarray(y)
    if y.size == 0 or y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s))


def pixel_auroc(maps, masks, max_pixels=4_000_000, seed=0) -> float:
    y = (masks > 0).reshape(-1)
    s = maps.reshape(-1)
    if y.size > max_pixels:
        idx = np.random.default_rng(seed).choice(y.size, max_pixels, replace=False)
        y, s = y[idx], s[idx]
    return _auc(y, s)


def image_scores(maps) -> np.ndarray:
    return maps.reshape(len(maps), -1).max(1)


def best_dice_threshold(maps, masks, n=30, stride=7):
    m = maps.reshape(-1)[::stride]
    g = (masks > 0).reshape(-1)[::stride]
    lo, hi = np.quantile(m, [0.5, 0.9999])
    best = (float(lo), 0.0)
    for t in np.linspace(lo, hi, n):
        p = m >= t
        tp = np.sum(p & g)
        d = 2 * tp / (p.sum() + g.sum() + EPS)
        if d > best[1]:
            best = (float(t), float(d))
    return best


def evaluate_maps(maps, masks, labels, thr_pix, thr_img) -> dict:
    maps = np.asarray(maps, np.float32)
    gt = np.asarray(masks) > 0
    labels = np.asarray(labels).astype(int)
    n = len(maps)
    scores = image_scores(maps)

    pred = maps >= thr_pix
    tp = float(np.sum(pred & gt))
    fp = float(np.sum(pred & ~gt))
    fn = float(np.sum(~pred & gt))
    res = {
        "n_images": int(n),
        "n_defect": int(labels.sum()),
        "n_good": int((labels == 0).sum()),
        "thr_pix": float(thr_pix),
        "thr_img": float(thr_img),
        "pixel_auroc": pixel_auroc(maps, gt),
        "image_auroc": _auc(labels, scores),
        "iou": tp / (tp + fp + fn + EPS),
        "dice": 2 * tp / (2 * tp + fp + fn + EPS),
        "precision": tp / (tp + fp + EPS),
        "recall": tp / (tp + fn + EPS),
    }
    inter = (pred & gt).reshape(n, -1).sum(1)
    ps, gs = pred.reshape(n, -1).sum(1), gt.reshape(n, -1).sum(1)
    d = 2 * inter / (ps + gs + EPS)
    res["dice_per_image_mean"] = float(d[labels == 1].mean()) if labels.sum() else float("nan")

    pi = scores >= thr_img
    ti = labels == 1
    itp, ifp, ifn = np.sum(pi & ti), np.sum(pi & ~ti), np.sum(~pi & ti)
    res["img_accuracy"] = float(np.mean(pi == ti))
    res["img_precision"] = float(itp / (itp + ifp + EPS))
    res["img_recall"] = float(itp / (itp + ifn + EPS))
    res["img_f1"] = float(2 * itp / (2 * itp + ifp + ifn + EPS))

    thr_o, dice_o = best_dice_threshold(maps, gt)
    res["oracle_thr_pix"], res["oracle_dice"] = thr_o, dice_o
    return res


def defect_area_ratio(mask) -> float:
    """Доля площади дефекта в изображении."""
    return float((np.asarray(mask) > 0).mean())

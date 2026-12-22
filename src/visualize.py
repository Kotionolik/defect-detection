from __future__ import annotations

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def overlay_mask(img, mask, color=(255, 0, 0), alpha=0.5):
    out = img.copy().astype(np.float32)
    m = mask > 0
    out[m] = (1 - alpha) * out[m] + alpha * np.array(color, np.float32)
    out = out.astype(np.uint8)
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, color, 1)
    return out


def heatmap(img, amap, alpha=0.5, vmin=None, vmax=None):
    vmin = float(amap.min()) if vmin is None else vmin
    vmax = float(amap.max()) if vmax is None else vmax
    a = np.clip((amap - vmin) / (vmax - vmin + 1e-8), 0, 1)
    hm = cv2.applyColorMap((a * 255).astype(np.uint8), cv2.COLORMAP_JET)
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    return ((1 - alpha) * img + alpha * hm).astype(np.uint8)


def save_examples(path, images, maps, masks, labels, thr_pix, n_def=6, n_good=2, title=""):
    labels = np.asarray(labels)
    di = list(np.where(labels == 1)[0][:n_def])
    gi = list(np.where(labels == 0)[0][:n_good])
    idx = di + gi
    if not idx:
        return
    fig, axes = plt.subplots(len(idx), 4, figsize=(10, 2.6 * len(idx)), squeeze=False)
    for r, i in enumerate(idx):
        pred = (maps[i] >= thr_pix).astype(np.uint8)
        area = pred.mean() * 100
        views = [images[i], masks[i], heatmap(images[i], maps[i]), overlay_mask(images[i], pred)]
        names = ["изображение", "эталон", "карта аномальности", f"предсказание ({area:.2f}%)"]
        for c, (v, nme) in enumerate(zip(views, names)):
            axes[r, c].imshow(v, cmap="gray" if v.ndim == 2 else None)
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(nme, fontsize=9)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)

from __future__ import annotations

import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

AE_BLUR_SIGMA = 4


def dice_loss(logits, target):
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    den = p.sum((1, 2, 3)) + target.sum((1, 2, 3))
    return 1 - ((2 * inter + 1) / (den + 1)).mean()


def train_supervised(model, dataset, epochs, lr, device, bs=16, workers=2, log=print):
    loader = DataLoader(dataset, batch_size=bs, shuffle=True, num_workers=workers,
                        drop_last=len(dataset) > bs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    model.to(device)
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, m, _, _ in loader:
            x, m = x.to(device), m.to(device)
            logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, m) + dice_loss(logits, m)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(x)
            n += len(x)
        sched.step()
        log(f"[sup] эпоха {ep}/{epochs} loss={tot / n:.4f} ({time.time() - t0:.1f}с)")
    return model


def train_autoencoder(model, dataset, epochs, lr, device, bs=16, workers=2, log=print):
    loader = DataLoader(dataset, batch_size=bs, shuffle=True, num_workers=workers,
                        drop_last=len(dataset) > bs)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.to(device)
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, _, _, _ in loader:
            x = x.to(device)
            loss = F.mse_loss(model(x), x)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(x)
            n += len(x)
        log(f"[ae] эпоха {ep}/{epochs} mse={tot / n:.5f} ({time.time() - t0:.1f}с)")
    return model


def anomaly_map_ae(x, rec):
    err = ((x - rec) ** 2).mean(1).cpu().numpy()
    return np.stack([cv2.GaussianBlur(e, (0, 0), AE_BLUR_SIGMA) for e in err])


@torch.no_grad()
def predict(model, kind, dataset, device, bs=16, workers=2):
    model.eval().to(device)
    loader = DataLoader(dataset, batch_size=bs, shuffle=False, num_workers=workers)
    maps, masks, labels, images = [], [], [], []
    for x, m, _, _ in loader:
        xd = x.to(device)
        if kind == "sup":
            out = torch.sigmoid(model(xd))[:, 0].cpu().numpy()
        else:
            out = anomaly_map_ae(xd, model(xd))
        maps.append(out.astype(np.float32))
        masks.append(m[:, 0].numpy().astype(np.uint8))
        images.append((x.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8))
    labels = np.array([s["label"] for s in dataset.samples])
    return {"maps": np.concatenate(maps), "masks": np.concatenate(masks),
            "labels": labels, "images": np.concatenate(images)}

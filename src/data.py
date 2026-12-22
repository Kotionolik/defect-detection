from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood",
    "zipper",
]
EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def list_images(d) -> list[Path]:
    d = Path(d)
    if not d.exists():
        return []
    return sorted(p for p in d.iterdir() if p.suffix.lower() in EXTS)


def build_split(root, category: str, seed: int = 42, calib_frac: float = 0.1) -> dict:
    root = Path(root) / category
    if not (root / "test").exists():
        raise FileNotFoundError(f"Не найдена категория: {root}")
    rng = random.Random(seed)

    def smp(img: Path, defect: str) -> dict:
        if defect == "good":
            return {"image": str(img), "mask": None, "label": 0, "defect": "good"}
        m = root / "ground_truth" / defect / f"{img.stem}_mask.png"
        return {"image": str(img), "mask": str(m) if m.exists() else None,
                "label": 1, "defect": defect}

    defect_train, defect_eval = [], []
    for d in sorted(p for p in (root / "test").iterdir() if p.is_dir() and p.name != "good"):
        imgs = list_images(d)
        rng.shuffle(imgs)
        k = len(imgs) // 2
        defect_train += [smp(i, d.name) for i in imgs[:k]]
        defect_eval += [smp(i, d.name) for i in imgs[k:]]

    test_good = [smp(i, "good") for i in list_images(root / "test" / "good")]

    train_good = list_images(root / "train" / "good")
    rng.shuffle(train_good)
    n_cal = max(1, int(len(train_good) * calib_frac))
    calib, ae_train = train_good[:n_cal], train_good[n_cal:]
    sup_good = ae_train[: min(len(defect_train), len(ae_train))]

    return {
        "sup_train": defect_train + [smp(i, "good") for i in sup_good],
        "sup_eval": defect_eval + test_good,
        "full_test": defect_train + defect_eval + test_good,
        "ae_train": [smp(i, "good") for i in ae_train],
        "calib": [smp(i, "good") for i in calib],
    }

def make_blob_mask(h, w, rng, area_range=(0.005, 0.06)) -> np.ndarray:
    s = int(rng.integers(3, 9))
    noise = rng.random((s, s)).astype(np.float32)
    noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    noise = cv2.GaussianBlur(noise, (0, 0), sigmaX=max(2.0, h / 80))
    area = rng.uniform(*area_range)
    thr = np.quantile(noise, 1 - area)
    return (noise >= thr).astype(np.uint8)


def synth_defect(img: np.ndarray, src: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    kind = rng.choice(["blob_texture", "blob_color", "scratch"])
    if kind == "scratch":
        mask = np.zeros((h, w), np.uint8)
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        for _ in range(int(rng.integers(2, 6))):
            ang = rng.uniform(0, 2 * np.pi)
            ln = rng.uniform(0.05, 0.25) * w
            nx = int(np.clip(x + ln * np.cos(ang), 0, w - 1))
            ny = int(np.clip(y + ln * np.sin(ang), 0, h - 1))
            cv2.line(mask, (x, y), (nx, ny), 1, int(rng.integers(1, 4)))
            x, y = nx, ny
        color = rng.integers(0, 256, 3) if rng.random() < 0.5 else np.full(3, rng.choice([20, 235]))
        out = img.copy()
        out[mask > 0] = color.astype(np.uint8)
        return out, mask

    mask = make_blob_mask(h, w, rng)
    if kind == "blob_texture":
        s = np.roll(src, (int(rng.integers(0, h)), int(rng.integers(0, w))), axis=(0, 1)).astype(np.float32)
        s = np.clip(s * rng.uniform(0.6, 1.4) + rng.uniform(-40, 40), 0, 255)
    else:
        col = rng.integers(0, 256, 3).astype(np.float32)
        s = np.clip(col + rng.normal(0, 12, (h, w, 3)), 0, 255)
    m = (mask[..., None].astype(np.float32)) * rng.uniform(0.6, 1.0)
    out = img.astype(np.float32) * (1 - m) + s * m
    return out.astype(np.uint8), mask

class DefectDataset(Dataset):
    def __init__(self, samples, size=256, augment=False, synth_prob=0.0, seed=0):
        self.samples = list(samples)
        self.size = size
        self.augment = augment
        self.synth_prob = synth_prob
        self.seed = seed
        self._rng = None
        self._pool = [s["image"] for s in self.samples if s["label"] == 0]

    def __len__(self):
        return len(self.samples)

    def _get_rng(self):
        if self._rng is None:
            self._rng = np.random.default_rng((self.seed + torch.initial_seed()) % (2**32))
        return self._rng

    def _read_img(self, path):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"Не удалось прочитать {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)

    def __getitem__(self, idx):
        s = self.samples[idx]
        img = self._read_img(s["image"])
        if s["mask"] is not None:
            m = cv2.imread(s["mask"], cv2.IMREAD_GRAYSCALE)
            m = cv2.resize(m, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
            mask = (m > 127).astype(np.uint8)
        else:
            mask = np.zeros((self.size, self.size), np.uint8)
        label = s["label"]

        rng = self._get_rng()
        if self.synth_prob > 0 and label == 0 and rng.random() < self.synth_prob:
            src = self._read_img(self._pool[int(rng.integers(len(self._pool)))])
            img, mask = synth_defect(img, src, rng)
            label = 1
        if self.augment:
            if rng.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
            if rng.random() < 0.5:
                img, mask = img[::-1], mask[::-1]
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        y = torch.from_numpy(np.ascontiguousarray(mask)).unsqueeze(0).float()
        return x, y, label, idx

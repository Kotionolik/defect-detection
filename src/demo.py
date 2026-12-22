from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import anomaly_map_ae  # noqa: E402
from metrics import defect_area_ratio  # noqa: E402
from models import build_model  # noqa: E402
from visualize import heatmap, overlay_mask  # noqa: E402


def load_model(weights, device="cpu"):
    ck = torch.load(weights, map_location=device)
    model = build_model(ck["kind"], pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck


@torch.no_grad()
def inspect_image(model, ck, img_rgb, device="cpu"):
    size = ck["size"]
    img = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(img).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
    if ck["kind"] == "sup":
        amap = torch.sigmoid(model(x))[0, 0].cpu().numpy()
    else:
        amap = anomaly_map_ae(x, model(x))[0]
    score = float(amap.max())
    mask = (amap >= ck["thr_pix"]).astype(np.uint8)
    is_defect = score >= ck["thr_img"]
    if not is_defect:
        mask[:] = 0
    return {"img": img, "amap": amap, "mask": mask, "score": score, "is_defect": bool(is_defect),
            "area_ratio": defect_area_ratio(mask)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--mask", default=None)
    ap.add_argument("--save", default="demo_result.png")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(a.weights, device)
    img = cv2.cvtColor(cv2.imread(a.image, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    r = inspect_image(model, ck, img, device)

    panels = [r["img"], heatmap(r["img"], r["amap"]), overlay_mask(r["img"], r["mask"])]
    if a.mask:
        gt = cv2.imread(a.mask, cv2.IMREAD_GRAYSCALE)
        gt = (cv2.resize(gt, (ck["size"], ck["size"]), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
        panels.append(overlay_mask(r["img"], gt, color=(0, 255, 0)))
    cv2.imwrite(a.save, cv2.cvtColor(np.concatenate(panels, 1), cv2.COLOR_RGB2BGR))
    print(json.dumps({"решение": "ДЕФЕКТ" if r["is_defect"] else "норма",
                      "оценка_аномальности": round(r["score"], 4),
                      "доля_площади_дефекта_%": round(r["area_ratio"] * 100, 3),
                      "файл": a.save}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Özel Türk Yemekhane / Tabldot Veri Seti için YOLO11s Eğitimi (RTX 4060 GPU).

Kullanım:
  python train_yolo.py --data data/tabldot_dataset/data.yaml --epochs 80 --batch 16
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
from ultralytics import YOLO


def train_tabldot_yolo(args):
    model = YOLO(args.weights)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=0,
        project="runs/tabldot",
        name=args.name,
        exist_ok=True,
        hsv_h=0.0,       # Veri seti gri tonlamalı olduğu için renk kaydırması kapalı
        hsv_s=0.0,
        hsv_v=0.25,
        degrees=15.0,
        translate=0.08,
        scale=0.30,
        fliplr=0.5,
        flipud=0.2,
        mosaic=0.8,
        mixup=0.1,
        workers=2,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    out_pt = Path(args.output)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    if best_pt.exists():
        shutil.copy2(best_pt, out_pt)
        print(f"En iyi model kaydedildi -> {out_pt}")

    metrics = model.val(data=args.data, imgsz=args.imgsz, device=0)
    print(
        f"Validation | mAP50={metrics.box.map50:.4f} | "
        f"mAP50-95={metrics.box.map:.4f} | "
        f"Precision={metrics.box.mp:.4f} | Recall={metrics.box.mr:.4f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tabldot YOLO11s Eğitimi")
    parser.add_argument("--data", default="data/tabldot_dataset/data.yaml")
    parser.add_argument("--weights", default="yolo11s.pt")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--name", default="yolo11s_tabldot")
    parser.add_argument("--output", default="models/tabldot_yolo.pt")
    train_tabldot_yolo(parser.parse_args())

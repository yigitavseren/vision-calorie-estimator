"""Web arayüzü ve doğrulama testleri için sentetik gerçekçi tabak test görselleri üretir."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.pipeline.calorie_estimator import CalorieEstimator


def _make_wood_table(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    base = np.full((h, w, 3), (62, 86, 118), dtype=np.float32)  # sıcak ahşap BGR
    noise = rng.normal(0, 8, (h, w, 1)).astype(np.float32)
    stripes = (np.sin(np.linspace(0, 32, h))[:, None, None] * 6.0).astype(np.float32)
    img = np.clip(base + noise + stripes, 0, 255).astype(np.uint8)
    return img


def _draw_plate(img: np.ndarray, cx: int, cy: int, radius: int) -> None:
    cv2.circle(img, (cx + 6, cy + 8), radius + 4, (38, 52, 72), -1)  # gölge
    cv2.circle(img, (cx, cy), radius, (242, 244, 247), -1)           # beyaz tabak
    cv2.circle(img, (cx, cy), radius, (190, 196, 205), 3)            # dış kenar
    cv2.circle(img, (cx, cy), int(radius * 0.78), (226, 230, 236), 2) # iç halka


def generate_all() -> None:
    out_dir = ROOT / "data" / "eval_synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    est = CalorieEstimator(ROOT / "data" / "nutrition_db.json")

    specs = [
        {
            "filename": "demo_pizza_plate.jpg",
            "mask_filename": "demo_pizza_plate_mask.png",
            "food_key": "pizza",
            "plate_cm": 28.0,
            "plate_radius": 225,
            "kind": "pizza",
        },
        {
            "filename": "demo_kofte_plate.jpg",
            "mask_filename": "demo_kofte_plate_mask.png",
            "food_key": "kofte",
            "plate_cm": 26.0,
            "plate_radius": 215,
            "kind": "kofte",
        },
        {
            "filename": "demo_salad_plate.jpg",
            "mask_filename": "demo_salad_plate_mask.png",
            "food_key": "caesar_salad",
            "plate_cm": 26.0,
            "plate_radius": 210,
            "kind": "salad",
        },
    ]

    h, w = 640, 760
    cx, cy = w // 2, h // 2
    gt_records = []

    for spec in specs:
        img = _make_wood_table(h, w, rng)
        r = spec["plate_radius"]
        _draw_plate(img, cx, cy, r)
        mask = np.zeros((h, w), dtype=np.uint8)

        if spec["kind"] == "pizza":
            pr = 150
            cv2.circle(img, (cx, cy), pr, (95, 165, 222), -1)  # hamur kenar
            cv2.circle(img, (cx, cy), pr - 16, (52, 92, 205), -1)  # domates sosu
            cv2.circle(img, (cx, cy), pr - 24, (115, 205, 238), -1)  # erimiş peynir
            for ang in range(0, 360, 45):
                px = int(cx + 78 * np.cos(np.deg2rad(ang)))
                py = int(cy + 78 * np.sin(np.deg2rad(ang)))
                cv2.circle(img, (px, py), 18, (34, 42, 168), -1)  # sucuk/pepperoni
            cv2.circle(mask, (cx, cy), pr, 255, -1)

        elif spec["kind"] == "kofte":
            offsets = [(-62, -35), (5, -42), (68, -22), (-42, 36), (34, 44)]
            for dx, dy in offsets:
                cv2.ellipse(img, (cx + dx, cy + dy), (42, 26), 18, 0, 360, (42, 62, 104), -1)
                cv2.ellipse(mask, (cx + dx, cy + dy), (42, 26), 18, 0, 360, 255, -1)

        elif spec["kind"] == "salad":
            cv2.circle(img, (cx, cy), 135, (48, 138, 56), -1)
            cv2.circle(mask, (cx, cy), 135, 255, -1)
            for _ in range(38):
                dx = int(rng.integers(-95, 95))
                dy = int(rng.integers(-95, 95))
                if dx * dx + dy * dy <= 105 * 105:
                    color = (38, 52, 208) if rng.random() > 0.45 else (58, 178, 92)
                    cv2.circle(img, (cx + dx, cy + dy), int(rng.integers(10, 20)), color, -1)

        # Doğal doku gürültüsü ekle
        tex = rng.normal(0, 6, img.shape).astype(np.float32)
        fg_b = mask > 0
        noisy = np.clip(img.astype(np.float32) + tex, 0, 255).astype(np.uint8)
        img[fg_b] = noisy[fg_b]

        cv2.imwrite(str(out_dir / spec["filename"]), img)
        cv2.imwrite(str(out_dir / spec["mask_filename"]), mask)

        px_per_cm = (2.0 * r) / spec["plate_cm"]
        gt_area_cm2 = float(np.sum(mask > 0)) / (px_per_cm ** 2)
        gt_cal = est.estimate(spec["food_key"], gt_area_cm2, plate_detected=True, classification_confidence=1.0)

        gt_records.append(
            {
                "filename": spec["filename"],
                "mask_filename": spec["mask_filename"],
                "food_key": spec["food_key"],
                "plate_cm": spec["plate_cm"],
                "plate_diameter_px": 2 * r,
                "gt_area_cm2": round(gt_area_cm2, 2),
                "expected_kcal": gt_cal.estimated_kcal,
            }
        )

    with open(out_dir / "ground_truth.json", "w", encoding="utf-8") as f:
        json.dump(gt_records, f, indent=2, ensure_ascii=False)
    print(f"{len(gt_records)} adet demo test görseli üretildi -> {out_dir}")


if __name__ == "__main__":
    generate_all()

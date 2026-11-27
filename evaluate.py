"""Pipeline değerlendirme ve doğrulama metrikleri scripti.

Ölçülen metrikler:
- Tabak çapı kalibrasyon bağıl hatası (%)
- Segmentasyon IoU (Intersection over Union) ve Dice skoru
- Kalori tahmini MAE (kcal) ve MAPE (%)
"""

from __future__ import annotations

import json
from pathlib import Path
import cv2
import numpy as np

from src.pipeline.analyzer import FoodAnalysisPipeline


def evaluate_on_ground_truth(project_root: Path) -> dict:
    gt_path = project_root / "data" / "eval_synthetic" / "ground_truth.json"
    if not gt_path.exists():
        raise FileNotFoundError(f"Ground truth bulunamadı: {gt_path}")

    with open(gt_path, "r", encoding="utf-8") as f:
        samples = json.load(f)

    pipeline = FoodAnalysisPipeline(project_root)
    ious = []
    dices = []
    plate_errs = []
    kcal_abs_errs = []
    kcal_pct_errs = []
    per_sample = []

    for item in samples:
        img_path = project_root / "data" / "eval_synthetic" / item["filename"]
        mask_path = project_root / "data" / "eval_synthetic" / item["mask_filename"]
        img_bgr = cv2.imread(str(img_path))
        gt_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        assert img_bgr is not None and gt_mask is not None, f"Eksik eval dosyası: {img_path}"
        if gt_mask.ndim == 3:
            gt_mask = gt_mask[:, :, 0]

        res = pipeline.analyze(
            image_bgr=img_bgr,
            reference_plate_cm=item["plate_cm"],
            manual_food_key=item["food_key"],
            include_visuals=False,
        )

        # Segmentasyon IoU ve Dice (aynı çözünürlükte)
        from src.pipeline.preprocessing import preprocess_image
        from src.pipeline.plate_calibration import calibrate_plate
        from src.pipeline.segmentation import segment_food

        prep = preprocess_image(img_bgr, max_side=720)
        calib = calibrate_plate(prep.enhanced_bgr, prep.gray, reference_plate_cm=item["plate_cm"])
        seg = segment_food(prep.enhanced_bgr, prep.lab, prep.hsv, calib.plate_mask, calib.cm2_per_px2)

        gt_resized = cv2.resize(gt_mask, (seg.food_mask.shape[1], seg.food_mask.shape[0]), interpolation=cv2.INTER_NEAREST) > 127
        pred_bool = seg.food_mask > 0

        inter = int(np.sum(gt_resized & pred_bool))
        union = int(np.sum(gt_resized | pred_bool))
        iou = inter / max(1, union)
        dice = (2 * inter) / max(1, int(np.sum(gt_resized)) + int(np.sum(pred_bool)))

        gt_plate_px = item["plate_diameter_px"] * prep.scale_factor
        plate_err_pct = abs(calib.detected_diameter_px - gt_plate_px) / max(1.0, gt_plate_px) * 100.0

        est_kcal = res["calorie_estimation"]["estimated_kcal"]
        gt_kcal = item["expected_kcal"]
        abs_err = abs(est_kcal - gt_kcal)
        pct_err = abs_err / max(1.0, gt_kcal) * 100.0

        ious.append(iou)
        dices.append(dice)
        plate_errs.append(plate_err_pct)
        kcal_abs_errs.append(abs_err)
        kcal_pct_errs.append(pct_err)

        per_sample.append(
            {
                "filename": item["filename"],
                "food_key": item["food_key"],
                "plate_method": calib.method,
                "plate_err_pct": round(plate_err_pct, 2),
                "iou": round(iou, 3),
                "dice": round(dice, 3),
                "pred_kcal": est_kcal,
                "expected_kcal": gt_kcal,
                "kcal_err_pct": round(pct_err, 2),
            }
        )

    summary = {
        "mean_iou": round(float(np.mean(ious)), 3),
        "mean_dice": round(float(np.mean(dices)), 3),
        "mean_plate_error_pct": round(float(np.mean(plate_errs)), 2),
        "calorie_mae_kcal": round(float(np.mean(kcal_abs_errs)), 1),
        "calorie_mape_pct": round(float(np.mean(kcal_pct_errs)), 2),
        "samples": per_sample,
    }
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    report = evaluate_on_ground_truth(root)
    print(json.dumps(report, indent=2, ensure_ascii=False))

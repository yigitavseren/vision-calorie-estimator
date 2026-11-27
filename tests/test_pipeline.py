"""Görüntü işleme ve kalori tahmin hattı için otomatik birim ve entegrasyon testleri."""

from __future__ import annotations

from pathlib import Path
import sys
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import app
from evaluate import evaluate_on_ground_truth
from src.pipeline.analyzer import FoodAnalysisPipeline
from src.pipeline.calorie_estimator import CalorieEstimator
from src.pipeline.plate_calibration import calibrate_plate
from src.pipeline.preprocessing import preprocess_image


def test_preprocessing_metrics():
    img = np.full((500, 700, 3), 120, dtype=np.uint8)
    cv2.circle(img, (350, 250), 140, (240, 240, 240), -1)
    res = preprocess_image(img, max_side=600)
    assert res.enhanced_bgr.shape[:2] == (429, 600)
    assert res.metrics["mean_brightness"] > 0
    assert res.metrics["sharpness_laplacian"] > 0


def test_plate_calibration_circle():
    img = np.full((600, 600, 3), 70, dtype=np.uint8)
    cv2.circle(img, (300, 300), 180, (240, 240, 240), -1)
    cv2.circle(img, (300, 300), 180, (160, 160, 160), 3)
    prep = preprocess_image(img, max_side=600)
    calib = calibrate_plate(prep.enhanced_bgr, prep.gray, reference_plate_cm=26.0)
    assert calib.plate_detected is True
    assert abs(calib.detected_diameter_px - 360.0) <= 25.0


def test_calorie_estimator_physics():
    est = CalorieEstimator(ROOT / "data" / "nutrition_db.json")
    res = est.estimate("pizza", area_cm2=320.0, plate_detected=True, classification_confidence=0.9)
    assert res.estimated_grams > 100
    assert res.kcal_min < res.estimated_kcal < res.kcal_max
    assert res.protein_g > 0 and res.carbs_g > 0 and res.fat_g > 0


def test_ground_truth_evaluation():
    report = evaluate_on_ground_truth(ROOT)
    assert report["mean_plate_error_pct"] < 8.0
    assert report["mean_iou"] >= 0.65
    assert report["calorie_mape_pct"] < 25.0


def test_flask_api_endpoints():
    client = app.test_client()
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.get_json()["status"] == "ok"

    r_analyze = client.post(
        "/api/analyze",
        data={"demo_name": "lahmacun.jpg", "plate_cm": "26", "manual_food": "auto"},
    )
    assert r_analyze.status_code == 200
    payload = r_analyze.get_json()
    assert "calorie_estimation" in payload
    assert "items" in payload and len(payload["items"]) >= 1
    assert "totals" in payload
    assert "visuals" in payload
    assert payload["visuals"]["calibration"].startswith("data:image/jpeg;base64,")
    assert payload["visuals"]["hsv_heatmap"].startswith("data:image/jpeg;base64,")
    assert payload["visuals"]["sobel_texture"].startswith("data:image/jpeg;base64,")
    assert payload["visuals"]["clahe_histogram"].startswith("data:image/jpeg;base64,")
    assert payload["visuals"]["seam_profile"].startswith("data:image/jpeg;base64,")

    r_recalc = client.post(
        "/api/recalculate",
        json={
            "plate_detected": True,
            "portion_mult": 1.0,
            "items": [
                {"food_key": "mercimek_corbasi", "area_cm2": 120.0},
                {"food_key": "pirinc_pilavi", "area_cm2": 110.0},
            ],
        },
    )
    assert r_recalc.status_code == 200
    recalc_data = r_recalc.get_json()
    assert recalc_data["totals"]["item_count"] == 2
    assert recalc_data["totals"]["estimated_kcal"] > 250


def test_cafeteria_tray_multi_food():
    """Bölmeli yemekhane tepsisinde (tabldot) çoklu yemek tespiti ve birleştirme testi."""
    soup = cv2.imread(str(ROOT / "data" / "demo_samples" / "mercimek_corbasi.jpg"))
    pizza = cv2.imread(str(ROOT / "data" / "demo_samples" / "pizza.jpg"))
    iskender = cv2.imread(str(ROOT / "data" / "demo_samples" / "iskender_kebap.jpg"))
    assert soup is not None and pizza is not None and iskender is not None

    # 3 bölmeli metal yemekhane tabldotu oluştur
    tray = np.full((640, 880, 3), (45, 55, 68), dtype=np.uint8)  # masa
    cv2.rectangle(tray, (50, 50), (830, 590), (200, 204, 210), -1)  # krom tepsi
    cv2.rectangle(tray, (50, 50), (830, 590), (130, 136, 145), 4)

    def paste_crop(src, x1, y1, x2, y2):
        sh, sw = src.shape[:2]
        crop = src[int(sh * 0.15):int(sh * 0.85), int(sw * 0.15):int(sw * 0.85)]
        tray[y1:y2, x1:x2] = cv2.resize(crop, (x2 - x1, y2 - y1))

    paste_crop(soup, 90, 90, 410, 315)
    paste_crop(pizza, 460, 90, 790, 315)
    paste_crop(iskender, 90, 355, 790, 550)

    pipe = FoodAnalysisPipeline(ROOT)
    res = pipe.analyze(
        tray,
        reference_plate_cm=36.0,
        plate_mode="multi",
        container_type="tray",
        include_visuals=False,
    )
    assert res["calibration"]["is_tray"] is True
    assert res["item_count"] >= 2
    assert res["totals"]["estimated_kcal"] > 200

    # 4-Bölümlü izole tabldot modu testi
    res_4z = pipe.analyze(
        tray,
        reference_plate_cm=36.0,
        plate_mode="four_zone",
        container_type="tray",
        include_visuals=False,
    )
    assert res_4z["four_zone_used"] is True
    assert len(res_4z["zone_diagnostics"]) == 4
    assert res_4z["item_count"] >= 3

    # Eğitilmiş 40 sınıflı YOLO11s tabldot modelinin gerçek doğrulama tepsisi üzerindeki testi
    sample_tray = ROOT / "data" / "tabldot_dataset" / "valid" / "images" / "Data48_jpeg.rf.e6a5b046617db79cbf7a9265f8424d58.jpg"
    if sample_tray.exists():
        res_td = pipe.analyze(
            cv2.imread(str(sample_tray)),
            reference_plate_cm=36.0,
            plate_mode="multi",
            container_type="tray",
            include_visuals=False,
        )
        assert res_td["item_count"] >= 2
        assert any(it["food_key"] == "pirinc_pilavi" for it in res_td["items"])


if __name__ == "__main__":
    test_preprocessing_metrics()
    test_plate_calibration_circle()
    test_calorie_estimator_physics()
    test_ground_truth_evaluation()
    test_flask_api_endpoints()
    test_cafeteria_tray_multi_food()
    print("ALL TESTS PASSED")

"""Yemek Tanıma ve Kalori Tahmini - Flask Web Uygulaması."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory

from src.pipeline.analyzer import FoodAnalysisPipeline

PROJECT_ROOT = Path(__file__).resolve().parent
DEMO_DIR = PROJECT_ROOT / "data" / "demo_samples"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB

_pipeline: FoodAnalysisPipeline | None = None


def get_pipeline() -> FoodAnalysisPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = FoodAnalysisPipeline(PROJECT_ROOT)
    return _pipeline


@app.route("/")
def index():
    pipeline = get_pipeline()
    foods = pipeline.estimator.list_foods()
    demos = []
    label_map = {
        "mercimek_corbasi": "Mercimek Çorbası",
        "lahmacun": "Lahmacun",
        "iskender_kebap": "İskender Kebap",
        "pizza": "Pizza",
        "tabldot_karma": "Karma Tabak / Tabldot",
    }
    if DEMO_DIR.exists():
        for p in sorted(DEMO_DIR.glob("*.jpg")) + sorted(DEMO_DIR.glob("*.png")):
            demos.append(
                {
                    "filename": p.name,
                    "label": label_map.get(p.stem, p.stem.replace("_", " ").title()),
                }
            )
    return render_template("index.html", foods=foods, demos=demos, foods_json=foods)


@app.route("/demo/<path:filename>")
def serve_demo(filename: str):
    return send_from_directory(DEMO_DIR, filename)


@app.route("/api/health")
def health():
    pipeline = get_pipeline()
    return jsonify(
        {
            "status": "ok",
            "device": str(pipeline.classifier.device),
            "model_mode": pipeline.classifier.model_mode,
            "yolo_active": pipeline.yolo_weights.exists(),
            "tabldot_yolo_active": pipeline.tabldot_detector.available,
        }
    )


@app.route("/api/analyze", methods=["POST"])
def analyze():
    pipeline = get_pipeline()
    plate_cm = float(request.form.get("plate_cm", 26.0))
    portion_mult = float(request.form.get("portion_mult", 1.0))
    manual_food = request.form.get("manual_food", "auto")
    plate_mode = request.form.get("plate_mode", "auto")
    container_type = request.form.get("container_type", "auto")
    demo_name = request.form.get("demo_name", "").strip()

    image_bgr = None
    if "image" in request.files and request.files["image"].filename:
        raw_bytes = request.files["image"].read()
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    elif demo_name:
        demo_path = (DEMO_DIR / demo_name).resolve()
        if demo_path.parent == DEMO_DIR.resolve() and demo_path.exists():
            image_bgr = cv2.imread(str(demo_path))

    if image_bgr is None:
        return jsonify({"error": "Geçerli bir yemek fotoğrafı yükleyin veya örnek görsel seçin."}), 400

    result = pipeline.analyze(
        image_bgr=image_bgr,
        reference_plate_cm=plate_cm,
        manual_food_key=manual_food,
        portion_multiplier=portion_mult,
        plate_mode=plate_mode,
        container_type=container_type,
        include_visuals=True,
    )
    return jsonify(result)


@app.route("/api/recalculate", methods=["POST"])
def recalculate():
    """Karma tabakta kullanıcının tekil satır sınıfı düzeltmesi sonrası kaloriyi yeniden hesaplar."""
    pipeline = get_pipeline()
    data = request.get_json(silent=True) or {}
    items_req = data.get("items", [])
    plate_detected = bool(data.get("plate_detected", True))
    portion_mult = float(data.get("portion_mult", 1.0))

    recalculated = []
    for it in items_req:
        est = pipeline.estimator.estimate(
            food_key=it.get("food_key", "generic_meal"),
            area_cm2=float(it.get("area_cm2", 50.0)),
            plate_detected=plate_detected,
            classification_confidence=0.95,
            portion_multiplier=portion_mult,
        )
        recalculated.append(
            {
                "food_key": est.food_key,
                "display_name_tr": est.display_name_tr,
                "area_cm2": est.area_cm2,
                "estimated_volume_cm3": est.estimated_volume_cm3,
                "estimated_grams": est.estimated_grams,
                "estimated_kcal": est.estimated_kcal,
                "kcal_min": est.kcal_min,
                "kcal_max": est.kcal_max,
                "protein_g": est.protein_g,
                "carbs_g": est.carbs_g,
                "fat_g": est.fat_g,
                "color_hex": it.get("color_hex", "#10b981"),
            }
        )

    totals = {
        "summary_name": " + ".join(x["display_name_tr"] for x in recalculated) if len(recalculated) > 1 else (recalculated[0]["display_name_tr"] if recalculated else "-"),
        "item_count": len(recalculated),
        "area_cm2": round(sum(x["area_cm2"] for x in recalculated), 2),
        "estimated_volume_cm3": round(sum(x["estimated_volume_cm3"] for x in recalculated), 1),
        "estimated_grams": round(sum(x["estimated_grams"] for x in recalculated), 1),
        "estimated_kcal": sum(x["estimated_kcal"] for x in recalculated),
        "kcal_min": sum(x["kcal_min"] for x in recalculated),
        "kcal_max": sum(x["kcal_max"] for x in recalculated),
        "protein_g": round(sum(x["protein_g"] for x in recalculated), 1),
        "carbs_g": round(sum(x["carbs_g"] for x in recalculated), 1),
        "fat_g": round(sum(x["fat_g"] for x in recalculated), 1),
    }
    return jsonify({"items": recalculated, "totals": totals})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

"""Yemek Tanıma ve Kalori Tahmini - Flask Web Uygulaması."""

from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory, session

from evaluate import evaluate_on_ground_truth
from src.pipeline.analyzer import FoodAnalysisPipeline
from src.storage import AppStorage

PROJECT_ROOT = Path(__file__).resolve().parent
DEMO_DIR = PROJECT_ROOT / "data" / "demo_samples"
NUTRITION_DB_PATH = PROJECT_ROOT / "data" / "nutrition_db.json"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB


def _load_or_create_secret() -> str:
    env_key = os.environ.get("FLASK_SECRET_KEY")
    if env_key:
        return env_key
    secret_file = PROJECT_ROOT / "data" / ".secret_key"
    secret_file.parent.mkdir(parents=True, exist_ok=True)
    if secret_file.exists():
        return secret_file.read_text(encoding="utf-8").strip()
    key = secrets.token_hex(32)
    secret_file.write_text(key, encoding="utf-8")
    return key


app.secret_key = _load_or_create_secret()

_pipeline: FoodAnalysisPipeline | None = None
_storage: AppStorage | None = None
_eval_cache: dict | None = None


def get_pipeline() -> FoodAnalysisPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = FoodAnalysisPipeline(PROJECT_ROOT)
    return _pipeline


def get_storage() -> AppStorage:
    global _storage
    if _storage is None:
        _storage = AppStorage(PROJECT_ROOT)
    return _storage


def _current_user() -> dict | None:
    uid = session.get("user_id")
    if not uid:
        return None
    return get_storage().get_user_by_id(uid)


def _enrich_foods_with_images(foods: list[dict]) -> list[dict]:
    """Her yemek kaydına varsa fotoğraf URL'sini (mtime cache-bust ile) ekler."""
    img_dir = PROJECT_ROOT / "static" / "food_images"
    enriched = []
    for item in foods:
        key = item["key"]
        img_file = img_dir / f"{key}.jpg"
        enriched_item = dict(item)
        if img_file.exists():
            ver = int(img_file.stat().st_mtime)
            enriched_item["image_url"] = f"/static/food_images/{key}.jpg?v={ver}"
            enriched_item["has_custom_image"] = True
        elif (img_dir / "generic_meal.jpg").exists():
            enriched_item["image_url"] = "/static/food_images/generic_meal.jpg"
            enriched_item["has_custom_image"] = False
        else:
            enriched_item["image_url"] = "/demo/tabldot_karma.jpg"
            enriched_item["has_custom_image"] = False
        enriched.append(enriched_item)
    return enriched


@app.route("/")
def index():
    pipeline = get_pipeline()
    foods = _enrich_foods_with_images(pipeline.estimator.list_foods())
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
    reports_dir = PROJECT_ROOT / "static" / "reports"
    stats = {
        "total_foods": len(foods),
        "device": str(pipeline.classifier.device).upper(),
        "model_mode": pipeline.classifier.model_mode,
        "yolo_seg_active": pipeline.yolo_weights.exists(),
        "tabldot_yolo_active": pipeline.tabldot_detector.available,
        "has_adapter_plot": (reports_dir / "menu_adapter_curves.png").exists(),
        "has_yolo_plot": (reports_dir / "yolo_results.png").exists(),
        "has_yolo_pr": (reports_dir / "yolo_pr_curve.png").exists(),
    }
    return render_template(
        "index.html",
        foods=foods,
        demos=demos,
        foods_json=foods,
        stats=stats,
        current_user=_current_user(),
    )


# ==================== AUTH ENDPOINTS ====================

@app.route("/api/auth/me")
def auth_me():
    user = _current_user()
    return jsonify({"authenticated": user is not None, "user": user})


@app.route("/api/auth/login", methods=["POST"])
def auth_login():
    data = request.get_json(silent=True) or {}
    username = data.get("username", "")
    password = data.get("password", "")
    user = get_storage().authenticate_user(username, password)
    if user is None:
        return jsonify({"error": "Kullanıcı adı veya şifre hatalı."}), 401
    session["user_id"] = user["id"]
    session["role"] = user["role"]
    return jsonify({"user": user})


@app.route("/api/auth/register", methods=["POST"])
def auth_register():
    data = request.get_json(silent=True) or {}
    try:
        user = get_storage().register_user(
            username=data.get("username", ""),
            password=data.get("password", ""),
            display_name=data.get("display_name", ""),
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    session["user_id"] = user["id"]
    session["role"] = user["role"]
    return jsonify({"user": user})


@app.route("/api/auth/logout", methods=["POST"])
def auth_logout():
    session.clear()
    return jsonify({"ok": True})


# ==================== FOOD & ANALYZE ENDPOINTS ====================

@app.route("/api/foods")
def list_foods():
    pipeline = get_pipeline()
    foods = _enrich_foods_with_images(pipeline.estimator.list_foods())
    return jsonify({"foods": foods})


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
    raw_bytes: bytes | None = None
    if "image" in request.files and request.files["image"].filename:
        raw_bytes = request.files["image"].read()
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    elif demo_name:
        demo_path = (DEMO_DIR / demo_name).resolve()
        if demo_path.parent == DEMO_DIR.resolve() and demo_path.exists():
            raw_bytes = demo_path.read_bytes()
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

    user = _current_user()
    if user is not None:
        storage = get_storage()
        totals = result.get("totals") or result.get("calorie_estimation", {})
        thumb_url = storage.save_history_thumbnail(raw_bytes)
        entry = storage.add_history_entry(
            user_id=user["id"],
            summary_name=totals.get("summary_name", "Öğün"),
            total_kcal=totals.get("estimated_kcal", 0),
            total_grams=totals.get("estimated_grams", 0),
            protein_g=totals.get("protein_g", 0),
            carbs_g=totals.get("carbs_g", 0),
            fat_g=totals.get("fat_g", 0),
            items=result.get("items", []),
            image_url=thumb_url,
            plate_mode=plate_mode,
        )
        result["history_entry"] = entry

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
                "color_hex": it.get("color_hex", "#0284c7"),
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


# ==================== HISTORY ENDPOINTS ====================

@app.route("/api/history", methods=["GET", "POST", "DELETE"])
def history_collection():
    user = _current_user()
    if user is None:
        return jsonify({"error": "Oturum açmanız gerekiyor."}), 401
    storage = get_storage()

    if request.method == "GET":
        entries = storage.list_history(user["id"])
        return jsonify({"entries": entries, "daily_goal": user["daily_goal"]})

    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        entry = storage.add_history_entry(
            user_id=user["id"],
            summary_name=data.get("summary_name", "Öğün"),
            total_kcal=data.get("total_kcal", 0),
            total_grams=data.get("total_grams", 0),
            protein_g=data.get("protein_g", 0),
            carbs_g=data.get("carbs_g", 0),
            fat_g=data.get("fat_g", 0),
            items=data.get("items", []),
            image_url=data.get("image_url", "/static/food_images/generic_meal.jpg"),
            plate_mode=data.get("plate_mode", "library"),
        )
        return jsonify({"entry": entry})

    storage.clear_history(user["id"])
    return jsonify({"ok": True})


@app.route("/api/history/<int:entry_id>", methods=["DELETE"])
def history_item(entry_id: int):
    user = _current_user()
    if user is None:
        return jsonify({"error": "Oturum açmanız gerekiyor."}), 401
    deleted = get_storage().delete_history_entry(entry_id, user["id"])
    return jsonify({"deleted": deleted})


@app.route("/api/history/goal", methods=["POST"])
def history_goal():
    user = _current_user()
    if user is None:
        return jsonify({"error": "Oturum açmanız gerekiyor."}), 401
    data = request.get_json(silent=True) or {}
    goal = get_storage().update_daily_goal(user["id"], int(data.get("daily_goal", 2000)))
    return jsonify({"daily_goal": goal})


# ==================== ADMIN ONLY ENDPOINTS ====================

def _require_admin() -> tuple[dict | None, tuple | None]:
    user = _current_user()
    if user is None or user.get("role") != "admin":
        return None, (jsonify({"error": "Bu işlem için Admin yetkisi gerekiyor."}), 403)
    return user, None


@app.route("/api/admin/food-image/<food_key>", methods=["POST"])
def admin_upload_food_image(food_key: str):
    _, err = _require_admin()
    if err:
        return err
    pipeline = get_pipeline()
    if food_key not in pipeline.estimator.db:
        return jsonify({"error": "Geçersiz yemek anahtarı."}), 404
    if "image" not in request.files or not request.files["image"].filename:
        return jsonify({"error": "Lütfen bir resim dosyası seçin."}), 400
    raw = request.files["image"].read()
    try:
        base_url = get_storage().save_food_image(food_key, raw)
    except Exception:
        return jsonify({"error": "Geçersiz veya bozuk görsel dosyası."}), 400
    ver = int((PROJECT_ROOT / "static" / "food_images" / f"{food_key}.jpg").stat().st_mtime)
    return jsonify({"food_key": food_key, "image_url": f"{base_url}?v={ver}"})


@app.route("/api/admin/food/<food_key>", methods=["POST"])
def admin_update_food(food_key: str):
    _, err = _require_admin()
    if err:
        return err
    pipeline = get_pipeline()
    if food_key not in pipeline.estimator.db:
        return jsonify({"error": "Geçersiz yemek anahtarı."}), 404

    data = request.get_json(silent=True) or {}
    db = json.loads(NUTRITION_DB_PATH.read_text(encoding="utf-8"))
    entry = db[food_key]

    if "name" in data and str(data["name"]).strip():
        entry["display_name_tr"] = str(data["name"]).strip()
    for field in ("kcal_per_100g", "protein_per_100g", "carbs_per_100g", "fat_per_100g", "standard_portion_g"):
        if field in data:
            val = float(data[field])
            entry[field] = int(round(val)) if field == "standard_portion_g" else round(max(0.0, val), 2)

    NUTRITION_DB_PATH.write_text(json.dumps(db, ensure_ascii=False, indent=2), encoding="utf-8")
    pipeline.estimator.db[food_key] = entry
    foods = _enrich_foods_with_images(pipeline.estimator.list_foods())
    updated = next((f for f in foods if f["key"] == food_key), None)
    return jsonify({"food": updated})


@app.route("/api/admin/overview")
def admin_overview():
    _, err = _require_admin()
    if err:
        return err
    global _eval_cache
    if _eval_cache is None:
        try:
            _eval_cache = evaluate_on_ground_truth(PROJECT_ROOT)
        except Exception:
            _eval_cache = {}
    pipeline = get_pipeline()
    storage_stats = get_storage().get_admin_overview()
    return jsonify(
        {
            "storage": storage_stats,
            "evaluation": _eval_cache,
            "system": {
                "device": str(pipeline.classifier.device).upper(),
                "model_mode": pipeline.classifier.model_mode,
                "yolo_seg_active": pipeline.yolo_weights.exists(),
                "tabldot_yolo_active": pipeline.tabldot_detector.available,
            },
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

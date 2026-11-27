"""Uçtan uca yemek tanıma ve kalori tahmin pipeline orkestratörü (Tekli + Karma Tabak / Tabldot)."""

from __future__ import annotations

import base64
from dataclasses import asdict
from pathlib import Path
import time
import cv2
import numpy as np

from src.pipeline.preprocessing import preprocess_image
from src.pipeline.plate_calibration import calibrate_plate
from src.pipeline.segmentation import (
    FoodRegion,
    REGION_PALETTE_HEX,
    render_labeled_regions,
    segment_food,
)
from src.pipeline.classifier import ClassificationResult, FoodClassifier, PredictionCandidate
from src.pipeline.calorie_estimator import CalorieEstimator
from src.pipeline.tabldot_detector import TabldotYoloDetector


def _encode_bgr_to_base64_jpeg(image_bgr: np.ndarray, quality: int = 88) -> str:
    """OpenCV BGR görüntüsünü web arayüzünde göstermek için base64 data URI'ye çevirir."""
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _union_bbox(bboxes: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int]:
    x1 = min(b[0] for b in bboxes)
    y1 = min(b[1] for b in bboxes)
    x2 = max(b[0] + b[2] for b in bboxes)
    y2 = max(b[1] + b[3] for b in bboxes)
    return (x1, y1, x2 - x1, y2 - y1)


class FoodAnalysisPipeline:
    """Tüm görüntü işleme, çoklu yemek segmentasyonu, sınıflandırma ve kalori modüllerini birleştirir."""

    def __init__(self, project_root: str | Path) -> None:
        self.project_root = Path(project_root)
        self.nutrition_db_path = self.project_root / "data" / "nutrition_db.json"
        self.classifier_ckpt = self.project_root / "models" / "food_classifier.pth"
        self.yolo_weights = self.project_root / "models" / "yolo11n-seg.pt"
        if not self.yolo_weights.exists():
            alt = self.project_root / "models" / "yolov8n-seg.pt"
            if alt.exists():
                self.yolo_weights = alt

        self.classifier = FoodClassifier(
            nutrition_db_path=self.nutrition_db_path,
            checkpoint_path=self.classifier_ckpt,
        )
        self.estimator = CalorieEstimator(nutrition_db_path=self.nutrition_db_path)
        self.tabldot_detector = TabldotYoloDetector(self.project_root / "models" / "tabldot_yolo.pt")

    def _merge_classified_regions(
        self,
        regions: list[FoodRegion],
        cls_results: list[ClassificationResult],
        plate_detected: bool,
        portion_multiplier: float,
    ) -> list[dict]:
        """Aynı yemek sınıfına tahmin edilen alt bölgeleri birleştirir ve kalori hesaplar."""
        grouped: dict[str, dict] = {}
        for reg, cres in zip(regions, cls_results):
            top = cres.top_prediction
            fk = top.food_key
            if fk not in grouped:
                grouped[fk] = {
                    "food_key": fk,
                    "display_name_tr": top.display_name_tr,
                    "weighted_conf_sum": top.confidence * reg.area_px,
                    "area_px": reg.area_px,
                    "area_cm2": reg.area_cm2,
                    "piece_count": 1,
                    "bboxes": [reg.bbox],
                    "mask": reg.mask.copy(),
                    "top_k": [asdict(c) for c in cres.top_k],
                    "best_conf": top.confidence,
                }
            else:
                g = grouped[fk]
                g["weighted_conf_sum"] += top.confidence * reg.area_px
                g["area_px"] += reg.area_px
                g["area_cm2"] = round(g["area_cm2"] + reg.area_cm2, 2)
                g["piece_count"] += 1
                g["bboxes"].append(reg.bbox)
                g["mask"] = cv2.bitwise_or(g["mask"], reg.mask)
                if top.confidence > g["best_conf"]:
                    g["best_conf"] = top.confidence
                    g["top_k"] = [asdict(c) for c in cres.top_k]

        items: list[dict] = []
        ordered = sorted(grouped.values(), key=lambda x: x["area_px"], reverse=True)
        for idx, g in enumerate(ordered):
            avg_conf = round(g["weighted_conf_sum"] / max(1, g["area_px"]), 4)
            cal = self.estimator.estimate(
                food_key=g["food_key"],
                area_cm2=g["area_cm2"],
                plate_detected=plate_detected,
                classification_confidence=avg_conf,
                portion_multiplier=portion_multiplier,
            )
            cal_dict = asdict(cal)
            cal_dict["confidence"] = avg_conf
            cal_dict["piece_count"] = g["piece_count"]
            cal_dict["area_px"] = g["area_px"]
            cal_dict["bbox"] = _union_bbox(g["bboxes"])
            cal_dict["top_k"] = g["top_k"]
            cal_dict["color_hex"] = REGION_PALETTE_HEX[idx % len(REGION_PALETTE_HEX)]
            cal_dict["_mask"] = g["mask"]
            items.append(cal_dict)

        return items

    def analyze(
        self,
        image_bgr: np.ndarray,
        reference_plate_cm: float = 26.0,
        manual_food_key: str | None = None,
        portion_multiplier: float = 1.0,
        plate_mode: str = "auto",
        container_type: str = "auto",
        include_visuals: bool = True,
    ) -> dict:
        """Tekli veya karma tabak / yemekhane tabldotu üzerinde tam analizi çalıştırır."""
        t0 = time.perf_counter()

        # 1. Ön işleme
        prep = preprocess_image(image_bgr, max_side=720)

        # 2. Tabak / Tabldot tepsisi tespiti ve px -> cm kalibrasyonu
        calib = calibrate_plate(
            enhanced_bgr=prep.enhanced_bgr,
            gray=prep.gray,
            reference_plate_cm=reference_plate_cm,
            container_type=container_type,
        )

        multi_food = plate_mode in ("auto", "multi") and not (manual_food_key and manual_food_key != "auto")

        # 3. Segmentasyon (bölmeli tabldot + dokunan yemekler için K-Means adayları)
        seg = segment_food(
            enhanced_bgr=prep.enhanced_bgr,
            lab=prep.lab,
            hsv=prep.hsv,
            plate_mask=calib.plate_mask,
            cm2_per_px2=calib.cm2_per_px2,
            yolo_weights_path=self.yolo_weights if self.yolo_weights.exists() else None,
            is_tray=calib.is_tray,
            multi_food=multi_food,
        )

        # 4. Sınıflandırma (Tekli veya Karma Çoklu Bölge)
        is_manual = bool(manual_food_key and manual_food_key != "auto")
        multi_food_used = False
        items: list[dict] = []

        if is_manual or plate_mode == "single":
            cls_res = self.classifier.predict(
                image_bgr=prep.enhanced_bgr,
                food_mask=seg.food_mask,
                plate_mask=calib.plate_mask,
                yolo_detections=seg.yolo_detections,
                top_k=3,
            )
            chosen_key = manual_food_key if is_manual else cls_res.top_prediction.food_key
            conf_val = 0.95 if is_manual else cls_res.top_prediction.confidence
            cal = self.estimator.estimate(
                food_key=chosen_key,
                area_cm2=seg.total_area_cm2,
                plate_detected=calib.plate_detected,
                classification_confidence=conf_val,
                portion_multiplier=portion_multiplier,
            )
            ys, xs = np.where(seg.food_mask > 0)
            bbox = (
                (int(xs.min()), int(ys.min()), int(xs.max() - xs.min()), int(ys.max() - ys.min()))
                if len(xs) > 0
                else (0, 0, prep.enhanced_bgr.shape[1], prep.enhanced_bgr.shape[0])
            )
            item = asdict(cal)
            item.update(
                {
                    "confidence": conf_val,
                    "piece_count": len(seg.regions),
                    "area_px": seg.total_area_px,
                    "bbox": bbox,
                    "top_k": [asdict(c) for c in cls_res.top_k],
                    "color_hex": REGION_PALETTE_HEX[0],
                    "_mask": seg.food_mask,
                }
            )
            items = [item]
        else:
            # Öncelik: Özel eğitilmiş 40 sınıflı Türk Tabldot YOLO11s modeli (varsa)
            td_dets = []
            if self.tabldot_detector.available and (calib.is_tray or plate_mode in ("auto", "multi")):
                td_dets = self.tabldot_detector.detect(prep.original_bgr, conf=0.22)

            # Çoklu kase/bölme zaten bulunmuşsa tekil bir YOLO11s kutusunun çoklu tespiti ezmesine izin verme
            use_td = bool(
                td_dets
                and (
                    len(td_dets) >= 2
                    or (len(seg.regions) <= 1 and td_dets[0].confidence >= 0.62)
                )
            )
            if use_td:
                td_regions: list[FoodRegion] = []
                td_cls: list[ClassificationResult] = []
                low_conf_indices: list[int] = []
                low_conf_masks: list[np.ndarray] = []

                for idx, det in enumerate(td_dets[:8], start=1):
                    box_fg = cv2.bitwise_and(seg.food_mask, det.mask)
                    reg_mask = box_fg if np.sum(box_fg > 0) >= int(np.sum(det.mask > 0) * 0.35) else det.mask
                    area_px = max(1, int(np.sum(reg_mask > 0)))
                    area_cm2 = round(area_px * calib.cm2_per_px2, 2)
                    td_regions.append(
                        FoodRegion(
                            region_id=idx,
                            label_hint=det.db_key,
                            area_px=area_px,
                            area_cm2=area_cm2,
                            perimeter_px=0.0,
                            compactness=0.80,
                            bbox=det.bbox,
                            centroid_xy=(det.bbox[0] + det.bbox[2] // 2, det.bbox[1] + det.bbox[3] // 2),
                            source="tabldot_yolo11s",
                            mask=reg_mask,
                        )
                    )
                    tr_name = self.estimator.db.get(det.db_key, {}).get("display_name_tr", det.raw_class)
                    cand = PredictionCandidate(
                        food_key=det.db_key,
                        display_name_tr=tr_name,
                        confidence=det.confidence,
                        raw_label=f"YOLO11s:{det.raw_class}",
                    )
                    td_cls.append(
                        ClassificationResult(
                            top_prediction=cand,
                            top_k=[cand],
                            model_mode="tabldot_yolo11s + SigLIP-2",
                            device=str(self.classifier.device),
                        )
                    )
                    # Renkli görüntüde orta güvenli YOLO kutuları için SigLIP-2 renk doğrulaması hazırla
                    is_grayscale_input = (
                        np.array_equal(prep.enhanced_bgr[:, :, 0], prep.enhanced_bgr[:, :, 1])
                        and np.array_equal(prep.enhanced_bgr[:, :, 1], prep.enhanced_bgr[:, :, 2])
                    )
                    if not is_grayscale_input and det.confidence < 0.60 and det.db_key not in ("su", "ayran", "ekmek", "link"):
                        low_conf_indices.append(idx - 1)
                        low_conf_masks.append(reg_mask)

                if low_conf_masks:
                    siglip_res = self.classifier.predict_regions_batch(prep.enhanced_bgr, low_conf_masks, top_k=3)
                    for pos, sres in zip(low_conf_indices, siglip_res):
                        yolo_cand = td_cls[pos].top_prediction
                        sig_cand = sres.top_prediction
                        # SigLIP-2 çok yüksek güvenle farklı bir yemek gördüyse renkli doğrulamayı tercih et
                        if sig_cand.confidence >= 0.72 and sig_cand.food_key != yolo_cand.food_key:
                            td_cls[pos] = sres
                        else:
                            td_cls[pos].top_k = [yolo_cand] + [c for c in sres.top_k if c.food_key != yolo_cand.food_key][:2]
                items = self._merge_classified_regions(
                    td_regions,
                    td_cls,
                    plate_detected=calib.plate_detected,
                    portion_multiplier=portion_multiplier,
                )
                multi_food_used = len(items) >= 2
                cls_res = td_cls[0]
            # Durum A: Zaten ayrık >= 2 yemek bölgesi var (Tabldot bölmeleri veya tabaktaki ayrı yemekler)
            elif len(seg.regions) >= 2:
                significant = [
                    r for r in sorted(seg.regions, key=lambda x: x.area_px, reverse=True)
                    if r.area_px >= seg.total_area_px * 0.04
                ][:6]
                if not significant:
                    significant = seg.regions[:1]
                batch_cls = self.classifier.predict_regions_batch(
                    prep.enhanced_bgr,
                    [r.mask for r in significant],
                    top_k=3,
                )
                items = self._merge_classified_regions(
                    significant,
                    batch_cls,
                    plate_detected=calib.plate_detected,
                    portion_multiplier=portion_multiplier,
                )
                multi_food_used = len(items) >= 2
                cls_res = batch_cls[0]
            # Durum B: Tek birleşik bölge ama K-Means birbirine değen farklı renkli yemekler buldu
            elif len(seg.kmeans_split_candidates) >= 2:
                batch_cls = self.classifier.predict_regions_batch(
                    prep.enhanced_bgr,
                    [r.mask for r in seg.kmeans_split_candidates],
                    top_k=3,
                )
                split_items = self._merge_classified_regions(
                    seg.kmeans_split_candidates,
                    batch_cls,
                    plate_detected=calib.plate_detected,
                    portion_multiplier=portion_multiplier,
                )
                confident_distinct = [it for it in split_items if it["confidence"] >= 0.22]
                if len(split_items) >= 2 and (plate_mode == "multi" or len(confident_distinct) >= 2):
                    items = split_items
                    multi_food_used = True
                    cls_res = batch_cls[0]
                else:
                    # Tek yemekmiş -> aşırı bölmeyi iptal et, tam tabak tahminine dön
                    cls_res = self.classifier.predict(
                        image_bgr=prep.enhanced_bgr,
                        food_mask=seg.food_mask,
                        plate_mask=calib.plate_mask,
                        yolo_detections=seg.yolo_detections,
                        top_k=3,
                    )
            else:
                cls_res = self.classifier.predict(
                    image_bgr=prep.enhanced_bgr,
                    food_mask=seg.food_mask,
                    plate_mask=calib.plate_mask,
                    yolo_detections=seg.yolo_detections,
                    top_k=3,
                )

            if not items:
                cal = self.estimator.estimate(
                    food_key=cls_res.top_prediction.food_key,
                    area_cm2=seg.total_area_cm2,
                    plate_detected=calib.plate_detected,
                    classification_confidence=cls_res.top_prediction.confidence,
                    portion_multiplier=portion_multiplier,
                )
                ys, xs = np.where(seg.food_mask > 0)
                bbox = (
                    (int(xs.min()), int(ys.min()), int(xs.max() - xs.min()), int(ys.max() - ys.min()))
                    if len(xs) > 0
                    else (0, 0, prep.enhanced_bgr.shape[1], prep.enhanced_bgr.shape[0])
                )
                item = asdict(cal)
                item.update(
                    {
                        "confidence": cls_res.top_prediction.confidence,
                        "piece_count": len(seg.regions),
                        "area_px": seg.total_area_px,
                        "bbox": bbox,
                        "top_k": [asdict(c) for c in cls_res.top_k],
                        "color_hex": REGION_PALETTE_HEX[0],
                        "_mask": seg.food_mask,
                    }
                )
                items = [item]

        # Görselleştirmeleri final etiketli yemeklerle çiz
        mask_overlay_bgr, contour_vis_bgr = render_labeled_regions(
            prep.enhanced_bgr,
            calib.plate_mask,
            items,
        )

        # Toplamları hesapla ve JSON serileştirme için _mask alanını temizle
        total_kcal = sum(it["estimated_kcal"] for it in items)
        total_kcal_min = sum(it["kcal_min"] for it in items)
        total_kcal_max = sum(it["kcal_max"] for it in items)
        total_grams = round(sum(it["estimated_grams"] for it in items), 1)
        total_volume = round(sum(it["estimated_volume_cm3"] for it in items), 1)
        total_protein = round(sum(it["protein_g"] for it in items), 1)
        total_carbs = round(sum(it["carbs_g"] for it in items), 1)
        total_fat = round(sum(it["fat_g"] for it in items), 1)
        total_area = round(sum(it["area_cm2"] for it in items), 2)

        for it in items:
            it.pop("_mask", None)

        primary = items[0]
        summary_name = (
            " + ".join(it["display_name_tr"] for it in items)
            if len(items) > 1
            else primary["display_name_tr"]
        )

        # Geriye dönük uyumlu calorie_estimation özeti (toplam değerlerle)
        calorie_summary = dict(primary)
        calorie_summary.update(
            {
                "display_name_tr": summary_name,
                "area_cm2": total_area,
                "estimated_volume_cm3": total_volume,
                "estimated_grams": total_grams,
                "estimated_kcal": total_kcal,
                "kcal_min": total_kcal_min,
                "kcal_max": total_kcal_max,
                "protein_g": total_protein,
                "carbs_g": total_carbs,
                "fat_g": total_fat,
            }
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        serialized_regions = []
        for r in seg.regions:
            rd = asdict(r)
            rd.pop("mask", None)
            serialized_regions.append(rd)

        result = {
            "elapsed_ms": elapsed_ms,
            "multi_food_detected": multi_food_used,
            "item_count": len(items),
            "items": items,
            "totals": {
                "summary_name": summary_name,
                "item_count": len(items),
                "area_cm2": total_area,
                "estimated_volume_cm3": total_volume,
                "estimated_grams": total_grams,
                "estimated_kcal": total_kcal,
                "kcal_min": total_kcal_min,
                "kcal_max": total_kcal_max,
                "protein_g": total_protein,
                "carbs_g": total_carbs,
                "fat_g": total_fat,
            },
            "preprocessing": {
                "metrics": prep.metrics,
                "scale_factor": round(prep.scale_factor, 4),
            },
            "calibration": {
                "plate_detected": calib.plate_detected,
                "is_tray": calib.is_tray,
                "method": calib.method,
                "reference_diameter_cm": calib.reference_diameter_cm,
                "detected_diameter_px": calib.detected_diameter_px,
                "px_per_cm": calib.px_per_cm,
                "confidence": calib.confidence,
            },
            "segmentation": {
                "method_used": seg.method_used + (" + lab_kmeans_split" if multi_food_used and len(seg.regions) == 1 else ""),
                "total_area_px": seg.total_area_px,
                "total_area_cm2": seg.total_area_cm2,
                "plate_fill_ratio": seg.plate_fill_ratio,
                "region_count": len(items),
                "regions": serialized_regions,
                "yolo_detections": seg.yolo_detections,
            },
            "classification": {
                "model_mode": cls_res.model_mode,
                "device": cls_res.device,
                "manual_override": is_manual,
                "top_prediction": asdict(cls_res.top_prediction),
                "top_k": [asdict(c) for c in cls_res.top_k],
            },
            "calorie_estimation": calorie_summary,
        }

        if include_visuals:
            result["visuals"] = {
                "original": _encode_bgr_to_base64_jpeg(prep.original_bgr),
                "preprocessed": _encode_bgr_to_base64_jpeg(prep.enhanced_bgr),
                "edges": _encode_bgr_to_base64_jpeg(calib.edges_vis),
                "calibration": _encode_bgr_to_base64_jpeg(calib.overlay_bgr),
                "segmentation_mask": _encode_bgr_to_base64_jpeg(mask_overlay_bgr),
                "contours": _encode_bgr_to_base64_jpeg(contour_vis_bgr),
            }

        return result

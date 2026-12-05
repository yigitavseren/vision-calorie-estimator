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
    segment_four_compartments,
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

        multi_food = plate_mode in ("auto", "multi", "four_zone") and not (manual_food_key and manual_food_key != "auto")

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

        # Fiziksel tutarlılık koruması: Yakın çekim/perspektif tabakta Hough iç süslemeyi (ör. orta çemberi)
        # yakalamış ve gerçek yemek maskesi o dairenin dışına taşmışsa (> %112 doluluk),
        # kalibrasyon sınırını tüm yemeği kapsayan dış elips/çember ile yeniden ölçekle.
        plate_mask_px = max(1, int(np.sum(calib.plate_mask > 0)))
        if not calib.is_tray and seg.total_area_px > plate_mask_px * 1.12:
            fg_pts = cv2.findNonZero(seg.food_mask)
            if fg_pts is not None and len(fg_pts) >= 20:
                h_img, w_img = prep.enhanced_bgr.shape[:2]
                new_plate_mask = np.zeros((h_img, w_img), dtype=np.uint8)
                new_overlay = prep.enhanced_bgr.copy()
                if len(fg_pts) >= 50:
                    (ecx, ecy), (ma, mi), ang = cv2.fitEllipse(fg_pts)
                    maj = min(max(h_img, w_img) * 1.18, max(ma, mi) * 1.06)
                    mnr = min(max(h_img, w_img) * 1.10, max(20.0, min(ma, mi) * 1.06))
                    if mnr / max(1.0, maj) >= 0.45 and maj > calib.detected_diameter_px * 1.08:
                        new_diam_px = float(maj)
                        center_i = (int(round(ecx)), int(round(ecy)))
                        axes_i = (int(round(maj)), int(round(mnr)))
                        cv2.ellipse(new_plate_mask, (center_i, axes_i, ang), 255, -1)
                        cv2.ellipse(new_overlay, (center_i, axes_i, ang), (0, 230, 118), 3, cv2.LINE_AA)
                        cv2.circle(new_overlay, center_i, 5, (0, 230, 118), -1)
                        calib.plate_mask = new_plate_mask
                        calib.detected_diameter_px = round(new_diam_px, 2)
                        calib.px_per_cm = round(max(1.0, new_diam_px / max(10.0, calib.reference_diameter_cm)), 3)
                        calib.cm2_per_px2 = 1.0 / (calib.px_per_cm ** 2)
                        calib.method = "food_enclosing_ellipse"
                        lbl = f"{calib.method} | {calib.detected_diameter_px:.0f}px = {calib.reference_diameter_cm:.0f}cm ({calib.px_per_cm:.1f} px/cm)"
                        cv2.putText(new_overlay, lbl, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 3, cv2.LINE_AA)
                        cv2.putText(new_overlay, lbl, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 20, 20), 1, cv2.LINE_AA)
                        calib.overlay_bgr = new_overlay
                        seg.plate_area_px = max(1, int(np.sum(calib.plate_mask > 0)))
                        seg.total_area_cm2 = round(seg.total_area_px * calib.cm2_per_px2, 2)
                        seg.plate_fill_ratio = round(min(1.0, seg.total_area_px / float(seg.plate_area_px)), 3)
                        for reg in seg.regions:
                            reg.area_cm2 = round(reg.area_px * calib.cm2_per_px2, 2)
                        for cand in seg.kmeans_split_candidates:
                            cand.area_cm2 = round(cand.area_px * calib.cm2_per_px2, 2)

        # Auto modda dikdörtgen tepsi varsa VEYA tabakta >= 2 belirgin yemek bölgesi ayrılmışsa otomatik 4-Bölüm moduna geç
        dominant_ratio = (
            max(r.area_px for r in seg.regions) / max(1, seg.total_area_px)
            if seg.regions
            else 1.0
        )
        use_four_zone = (
            not (manual_food_key and manual_food_key != "auto")
            and (
                plate_mode == "four_zone"
                or (plate_mode == "auto" and (calib.is_tray or (len(seg.regions) >= 2 and dominant_ratio < 0.68)))
            )
        )

        # 4. Sınıflandırma (Tekli, 4-Bölümlü Tabldot veya Çoklu Bölge)
        is_manual = bool(manual_food_key and manual_food_key != "auto")
        multi_food_used = False
        items: list[dict] = []
        zone_diagnostics: list[dict] = []
        zone_grid_bgr: np.ndarray | None = None
        seam_profile_bgr: np.ndarray | None = None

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
        elif use_four_zone:
            zones, zone_grid_bgr, seam_profile_bgr = segment_four_compartments(
                enhanced_bgr=prep.enhanced_bgr,
                lab=prep.lab,
                hsv=prep.hsv,
                plate_mask=calib.plate_mask,
                global_food_mask=seg.food_mask,
                cm2_per_px2=calib.cm2_per_px2,
            )
            td_dets = self.tabldot_detector.detect(prep.original_bgr, conf=0.25) if self.tabldot_detector.available else []

            for z in zones:
                zx, zy, zw, zh = z.bbox
                local_mask = z.food_mask[zy:zy + zh, zx:zx + zw]
                # Bölme önizlemesi (konturlu kırpım)
                z_vis = z.crop_bgr.copy()
                z_tint = np.zeros_like(z_vis)
                z_tint[:, :] = (46, 204, 113)
                lm_bool = local_mask > 0
                if np.any(lm_bool):
                    z_vis[lm_bool] = cv2.addWeighted(z_vis, 0.58, z_tint, 0.42, 0)[lm_bool]

                if z.is_empty:
                    zone_diagnostics.append(
                        {
                            "zone_id": z.zone_id,
                            "zone_title": z.zone_title,
                            "is_empty": True,
                            "display_name_tr": "Boş Bölme",
                            "confidence": 1.0,
                            "fill_ratio": z.fill_ratio,
                            "area_cm2": 0.0,
                            "estimated_grams": 0.0,
                            "estimated_kcal": 0,
                            "top_k": [],
                            "color_hex": "#64748b",
                            "crop_b64": _encode_bgr_to_base64_jpeg(z_vis) if include_visuals else "",
                        }
                    )
                    continue

                # Her bölmeyi izole tekil yemek gibi sınıflandır (diğer bölmeler sızmaz)
                z_cls = self.classifier.predict(
                    image_bgr=z.crop_bgr,
                    food_mask=local_mask,
                    plate_mask=local_mask,
                    top_k=3,
                )

                # Yüksek güvenli YOLO11s tabldot kutusu bu bölmenin içindeyse özel durumları (su/ayran/ekmek/pilav) yakala
                matched_td = []
                for det in td_dets:
                    dx, dy, dw, dh = det.bbox
                    dcx, dcy = dx + dw // 2, dy + dh // 2
                    if zx <= dcx <= zx + zw and zy <= dcy <= zy + zh and det.confidence >= 0.65:
                        matched_td.append(det)
                if matched_td:
                    best_td = matched_td[0]
                    if best_td.db_key in ("su", "ayran", "ekmek", "link", "pirinc_pilavi", "mercimek_corbasi") and best_td.confidence >= 0.72:
                        tr_name = self.estimator.db.get(best_td.db_key, {}).get("display_name_tr", best_td.raw_class)
                        td_cand = PredictionCandidate(
                            food_key=best_td.db_key,
                            display_name_tr=tr_name,
                            confidence=best_td.confidence,
                            raw_label=f"YOLO11s:{best_td.raw_class}",
                        )
                        z_cls = ClassificationResult(
                            top_prediction=td_cand,
                            top_k=[td_cand] + [c for c in z_cls.top_k if c.food_key != best_td.db_key][:2],
                            model_mode="4-Bölüm (SigLIP-2 + YOLO11s)",
                            device=str(self.classifier.device),
                        )

                top = z_cls.top_prediction
                cal = self.estimator.estimate(
                    food_key=top.food_key,
                    area_cm2=z.area_cm2,
                    plate_detected=calib.plate_detected,
                    classification_confidence=top.confidence,
                    portion_multiplier=portion_multiplier,
                )
                color_hex = REGION_PALETTE_HEX[(z.zone_id - 1) % len(REGION_PALETTE_HEX)]
                item = asdict(cal)
                item.update(
                    {
                        "zone_id": z.zone_id,
                        "zone_title": z.zone_title,
                        "fill_ratio": z.fill_ratio,
                        "confidence": top.confidence,
                        "piece_count": 1,
                        "area_px": z.area_px,
                        "bbox": z.bbox,
                        "top_k": [asdict(c) for c in z_cls.top_k],
                        "color_hex": color_hex,
                        "_mask": z.food_mask,
                    }
                )
                items.append(item)
                zone_diagnostics.append(
                    {
                        "zone_id": z.zone_id,
                        "zone_title": z.zone_title,
                        "is_empty": False,
                        "display_name_tr": cal.display_name_tr,
                        "confidence": top.confidence,
                        "fill_ratio": z.fill_ratio,
                        "area_cm2": cal.area_cm2,
                        "estimated_grams": cal.estimated_grams,
                        "estimated_kcal": cal.estimated_kcal,
                        "top_k": [asdict(c) for c in z_cls.top_k],
                        "color_hex": color_hex,
                        "crop_b64": _encode_bgr_to_base64_jpeg(z_vis) if include_visuals else "",
                    }
                )

            if not items:
                # Tüm bölmeler boş eşiğinde kaldıysa genel tam kare fallback
                cls_res = self.classifier.predict(prep.enhanced_bgr, food_mask=seg.food_mask, plate_mask=calib.plate_mask, top_k=3)
            else:
                multi_food_used = len(items) >= 2
                cls_res = ClassificationResult(
                    top_prediction=PredictionCandidate(
                        food_key=items[0]["food_key"],
                        display_name_tr=items[0]["display_name_tr"],
                        confidence=items[0]["confidence"],
                        raw_label=items[0]["zone_title"],
                    ),
                    top_k=[PredictionCandidate(**c) for c in items[0]["top_k"]],
                    model_mode="4-Bölüm İzole Analiz (SigLIP-2 + YOLO11s)",
                    device=str(self.classifier.device),
                )
        else:
            # Öncelik: Özel eğitilmiş 40 sınıflı Türk Tabldot YOLO11s modeli (varsa)
            td_dets = []
            if self.tabldot_detector.available and (calib.is_tray or plate_mode in ("auto", "multi")):
                td_dets = self.tabldot_detector.detect(prep.original_bgr, conf=0.22)

            # Çoklu kase/bölme zaten bulunmuşsa veya tekil renkli tabak varsa gri-tonlamalı YOLO11s'nin tek başına ezmesine izin verme
            use_td = bool(
                td_dets
                and (
                    len(td_dets) >= 2
                    or (calib.is_tray and len(seg.regions) <= 1 and td_dets[0].confidence >= 0.62)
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

                # Yuvarlak tabakta auto moddayken ana bölge %70+ yer kaplıyorsa (ör. çorba+limon, iskender+biber) garnitürü ayırma
                dominant_ratio = significant[0].area_px / max(1, seg.total_area_px)
                if plate_mode == "auto" and not calib.is_tray and dominant_ratio >= 0.70:
                    cls_res = self.classifier.predict(
                        image_bgr=prep.enhanced_bgr,
                        food_mask=seg.food_mask,
                        plate_mask=calib.plate_mask,
                        yolo_detections=seg.yolo_detections,
                        top_k=3,
                    )
                else:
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
                whole_cls = self.classifier.predict(
                    image_bgr=prep.enhanced_bgr,
                    food_mask=seg.food_mask,
                    plate_mask=calib.plate_mask,
                    yolo_detections=seg.yolo_detections,
                    top_k=3,
                )
                # Auto modda tam tabak zaten yüksek güvenli tekil yemekse (Pizza, Lahmacun vb.) K-Means ile bölme
                if plate_mode == "auto" and not calib.is_tray and whole_cls.top_prediction.confidence >= 0.52:
                    cls_res = whole_cls
                else:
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
                    confident_distinct = [it for it in split_items if it["confidence"] >= 0.25]
                    if len(split_items) >= 2 and (plate_mode == "multi" or len(confident_distinct) >= 2):
                        items = split_items
                        multi_food_used = True
                        cls_res = batch_cls[0]
                    else:
                        cls_res = whole_cls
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
            "four_zone_used": bool(zone_diagnostics),
            "zone_diagnostics": zone_diagnostics,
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
            if seam_profile_bgr is None:
                _, _, seam_profile_bgr = segment_four_compartments(
                    enhanced_bgr=prep.enhanced_bgr,
                    lab=prep.lab,
                    hsv=prep.hsv,
                    plate_mask=calib.plate_mask,
                    global_food_mask=seg.food_mask,
                    cm2_per_px2=calib.cm2_per_px2,
                )
            result["visuals"] = {
                "original": _encode_bgr_to_base64_jpeg(prep.original_bgr),
                "preprocessed": _encode_bgr_to_base64_jpeg(prep.enhanced_bgr),
                "clahe_histogram": _encode_bgr_to_base64_jpeg(prep.histogram_vis_bgr),
                "hsv_heatmap": _encode_bgr_to_base64_jpeg(seg.hsv_heatmap_bgr),
                "sobel_texture": _encode_bgr_to_base64_jpeg(seg.sobel_texture_bgr),
                "edges": _encode_bgr_to_base64_jpeg(calib.edges_vis),
                "calibration": _encode_bgr_to_base64_jpeg(zone_grid_bgr if zone_grid_bgr is not None else calib.overlay_bgr),
                "seam_profile": _encode_bgr_to_base64_jpeg(seam_profile_bgr),
                "segmentation_mask": _encode_bgr_to_base64_jpeg(mask_overlay_bgr),
                "contours": _encode_bgr_to_base64_jpeg(contour_vis_bgr),
            }

        return result

"""Hibrit yemek segmentasyonu modülü (Tekli ve Karma Tabak / Tabldot destekli).

Klasik görüntü işleme aşamaları:
1. Tabak/tepsi iç çeperinden zemin rengi tahmini (LAB renk uzayı + düşük doygunluk önceliği).
2. Delta-E + HSV doygunluk + Otsu eşikleme ile ön maske.
3. Tabldot bölmeleri için metal/beyaz bölme ayracı baskılama.
4. GrabCut + Morfolojik Açma/Kapama + Bağlı Bileşen (Connected Components) analizi.
5. Aynı tabakta birbirine değen farklı yemekler için LAB + Uzamsal K-Means bölme.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import cv2
import numpy as np

COCO_FOOD_IDS = {
    45: ("bowl", "generic_meal"),
    46: ("banana", "muz"),
    47: ("apple", "elma"),
    48: ("sandwich", "sandwich"),
    49: ("orange", "portakal"),
    50: ("broccoli", "caesar_salad"),
    51: ("carrot", "caesar_salad"),
    52: ("hot dog", "hot_dog"),
    53: ("pizza", "pizza"),
    55: ("cake", "chocolate_cake"),
}

_YOLO_MODEL_CACHE: dict[str, object] = {}

REGION_PALETTE_BGR = [
    (113, 204, 46),   # Zümrüt yeşili
    (248, 189, 56),   # Gök mavisi
    (15, 196, 241),   # Altın sarısı
    (60, 76, 231),    # Mercan kırmızısı
    (182, 89, 155),   # Mor
    (211, 84, 0),     # Turuncu
]

REGION_PALETTE_HEX = [
    "#2ecc71",
    "#38bdf8",
    "#f1c40f",
    "#e74c3c",
    "#9b59b6",
    "#f97316",
]


@dataclass
class FoodRegion:
    """Segmentasyon ile çıkarılan her bir yemek bölgesi."""

    region_id: int
    label_hint: str | None
    area_px: int
    area_cm2: float
    perimeter_px: float
    compactness: float
    bbox: tuple[int, int, int, int]
    centroid_xy: tuple[int, int]
    source: str
    mask: np.ndarray = field(repr=False, default_factory=lambda: np.zeros((1, 1), dtype=np.uint8))


@dataclass
class CompartmentZone:
    """4 bölmeli tabldot / karma tabaktaki her bir izole bölme."""

    zone_id: int
    zone_title: str
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    food_mask: np.ndarray = field(repr=False)
    crop_bgr: np.ndarray = field(repr=False)
    area_px: int
    area_cm2: float
    fill_ratio: float
    is_empty: bool


@dataclass
class SegmentationResult:
    """Segmentasyon çıktıları ve görselleştirmeleri."""

    food_mask: np.ndarray
    total_area_px: int
    total_area_cm2: float
    plate_area_px: int
    plate_fill_ratio: float
    method_used: str
    regions: list[FoodRegion] = field(default_factory=list)
    kmeans_split_candidates: list[FoodRegion] = field(default_factory=list)
    yolo_detections: list[dict] = field(default_factory=list)
    mask_overlay_bgr: np.ndarray = field(default_factory=lambda: np.zeros((1, 1, 3), dtype=np.uint8))
    contour_vis_bgr: np.ndarray = field(default_factory=lambda: np.zeros((1, 1, 3), dtype=np.uint8))
    hsv_heatmap_bgr: np.ndarray = field(default_factory=lambda: np.zeros((1, 1, 3), dtype=np.uint8))
    sobel_texture_bgr: np.ndarray = field(default_factory=lambda: np.zeros((1, 1, 3), dtype=np.uint8))


def _classical_food_mask(
    enhanced_bgr: np.ndarray,
    lab: np.ndarray,
    hsv: np.ndarray,
    plate_mask: np.ndarray,
    is_tray: bool = False,
) -> np.ndarray:
    """Tabak/tabldot içi renk/doku ayrımına dayalı Otsu + Delta-E + GrabCut segmentasyonu."""
    h, w = plate_mask.shape
    plate_area = int(np.sum(plate_mask > 0))
    if plate_area == 0:
        return np.zeros((h, w), dtype=np.uint8)

    eroded_inner = cv2.erode(plate_mask, np.ones((25, 25), np.uint8))
    rim_ring = cv2.subtract(plate_mask, eroded_inner)
    neutral_rim = (rim_ring > 0) & (hsv[:, :, 1] <= 48)
    if np.sum(neutral_rim) >= 60:
        rim_pixels = lab[neutral_rim]
    else:
        rim_pixels = lab[rim_ring > 0]
    if len(rim_pixels) < 50:
        rim_pixels = lab[plate_mask > 0]

    plate_lab_med = np.median(rim_pixels.astype(np.float32), axis=0)
    delta_e = np.linalg.norm(lab.astype(np.float32) - plate_lab_med, axis=2)
    delta_e_norm = cv2.normalize(delta_e, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    plate_vals = delta_e_norm[plate_mask > 0]
    otsu_thresh, _ = cv2.threshold(plate_vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    color_fg = (delta_e_norm >= max(18, int(otsu_thresh * 0.85))).astype(np.uint8) * 255

    sat = hsv[:, :, 1]
    sat_fg = (sat >= 42).astype(np.uint8) * 255

    # Beyaz pirinç pilavı / cacık gibi düşük doygunluklu yemekleri kaçırmamak için yerel doku gradyanı ekle
    gray_l = lab[:, :, 0]
    gx = cv2.Sobel(gray_l, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_l, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)
    grad_smooth = cv2.GaussianBlur(grad_mag, (11, 11), 0)
    inner_safe = cv2.erode(plate_mask, np.ones((15, 15), np.uint8))
    texture_fg = ((grad_smooth >= 18.0) & (inner_safe > 0)).astype(np.uint8) * 255

    rough_fg = cv2.bitwise_or(color_fg, sat_fg)
    rough_fg = cv2.bitwise_or(rough_fg, texture_fg)
    rough_fg = cv2.bitwise_and(rough_fg, plate_mask)

    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    # Tepsi modunda bölmelerin birleşmemesi için daha küçük kapama çekirdeği kullan
    close_size = 7 if is_tray else 11
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    rough_fg = cv2.morphologyEx(rough_fg, cv2.MORPH_OPEN, k5)
    rough_fg = cv2.morphologyEx(rough_fg, cv2.MORPH_CLOSE, k_close)

    fg_ratio = float(np.sum(rough_fg > 0)) / float(plate_area)
    if 0.03 <= fg_ratio <= 0.94:
        gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
        gc_mask[plate_mask == 0] = cv2.GC_BGD
        gc_mask[rough_fg > 0] = cv2.GC_PR_FGD

        sure_fg = cv2.erode(rough_fg, k_close)
        if np.sum(sure_fg > 0) > 100:
            gc_mask[sure_fg > 0] = cv2.GC_FGD

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(enhanced_bgr, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
            refined = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
            refined = cv2.bitwise_and(refined, plate_mask)
            if np.sum(refined > 0) > plate_area * 0.02:
                rough_fg = refined
        except cv2.error:
            pass

    rough_fg = cv2.morphologyEx(rough_fg, cv2.MORPH_CLOSE, k_close)
    rough_fg = cv2.morphologyEx(rough_fg, cv2.MORPH_OPEN, k5)

    # Tepsi/tabldot modunda bölmeler arası ince metalik/beyaz çizgileri temizle
    if is_tray:
        gray_plate = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray_plate, (5, 5), 1.0), 40, 120)
        low_sat_barrier = (sat <= 32) & (delta_e_norm < max(26, int(otsu_thresh * 0.95)))
        rough_fg[low_sat_barrier & (edges > 0)] = 0
        rough_fg = cv2.morphologyEx(rough_fg, cv2.MORPH_OPEN, k5)

    return rough_fg


def _try_yolo_segmentation(
    enhanced_bgr: np.ndarray,
    weights_path: str | Path | None = None,
    conf: float = 0.22,
) -> tuple[list[np.ndarray], list[dict]]:
    """Yerel YOLO-Seg ağırlığı varsa kase/tabak ve COCO yemek örnek maskelerini döndürür."""
    if weights_path is None:
        return [], []
    weights_file = Path(weights_path)
    if not weights_file.exists():
        return [], []

    try:
        from ultralytics import YOLO
    except Exception:
        return [], []

    key = str(weights_file.resolve())
    model = _YOLO_MODEL_CACHE.get(key)
    if model is None:
        model = YOLO(key)
        _YOLO_MODEL_CACHE[key] = model

    results = model.predict(enhanced_bgr, conf=conf, verbose=False)
    if not results:
        return [], []

    res = results[0]
    h, w = enhanced_bgr.shape[:2]
    instance_masks: list[np.ndarray] = []
    detections: list[dict] = []

    if res.boxes is None or res.masks is None:
        return [], []

    masks_data = res.masks.data.cpu().numpy()
    for idx, box in enumerate(res.boxes):
        cls_id = int(box.cls[0].item())
        score = float(box.conf[0].item())
        if cls_id not in COCO_FOOD_IDS or idx >= len(masks_data):
            continue
        coco_name, db_key = COCO_FOOD_IDS[cls_id]
        m = cv2.resize(masks_data[idx], (w, h), interpolation=cv2.INTER_NEAREST)
        bin_mask = (m > 0.5).astype(np.uint8) * 255
        if np.sum(bin_mask > 0) < (h * w * 0.015):
            continue
        detections.append({"coco_class": coco_name, "db_key": db_key, "confidence": round(score, 3)})
        instance_masks.append(bin_mask)

    return instance_masks, detections


def _extract_regions_from_mask(
    mask: np.ndarray,
    cm2_per_px2: float,
    min_region_px: int,
    source: str,
    yolo_dets: list[dict] | None = None,
    start_id: int = 1,
) -> list[FoodRegion]:
    """İkili maskedeki bağlı bileşenlerden FoodRegion listesi çıkarır."""
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    regions: list[FoodRegion] = []
    region_idx = start_id - 1

    for lbl in range(1, num_labels):
        area_px = int(stats[lbl, cv2.CC_STAT_AREA])
        if area_px < min_region_px:
            continue
        region_idx += 1
        comp_mask = np.where(labels == lbl, 255, 0).astype(np.uint8)
        contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perimeter_px = float(sum(cv2.arcLength(c, True) for c in contours))
        compactness = float((4.0 * math.pi * area_px) / (perimeter_px ** 2)) if perimeter_px > 0 else 0.0

        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        cx, cy = int(round(centroids[lbl][0])), int(round(centroids[lbl][1]))
        area_cm2 = area_px * cm2_per_px2

        regions.append(
            FoodRegion(
                region_id=region_idx,
                label_hint=yolo_dets[0]["db_key"] if yolo_dets else None,
                area_px=area_px,
                area_cm2=round(area_cm2, 2),
                perimeter_px=round(perimeter_px, 2),
                compactness=round(compactness, 3),
                bbox=(x, y, bw, bh),
                centroid_xy=(cx, cy),
                source=source,
                mask=comp_mask,
            )
        )
    return regions


def _split_touching_foods_kmeans(
    food_mask: np.ndarray,
    lab: np.ndarray,
    cm2_per_px2: float,
    plate_area_px: int,
    k: int = 3,
) -> list[FoodRegion]:
    """Birbirine değen karma tabak yemeklerini LAB + konum uzayında K-Means ile böler."""
    ys, xs = np.where(food_mask > 0)
    if len(xs) < 600:
        return []

    h, w = food_mask.shape
    lab_pts = lab[ys, xs].astype(np.float32)
    # Renk + hafif uzamsal konum özniteliği (komşu piksellerin tutarlı kümeleşmesi için)
    x_norm = (xs.astype(np.float32) / max(1.0, float(w))) * 55.0
    y_norm = (ys.astype(np.float32) / max(1.0, float(h))) * 55.0
    features = np.column_stack([lab_pts, x_norm, y_norm])

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 1.0)
    _, labels, centers = cv2.kmeans(features, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)

    # Küme merkezleri renk olarak gerçekten farklı mı kontrol et (LAB Delta-E >= 22)
    lab_centers = centers[:, :3]
    min_pair_de = min(
        float(np.linalg.norm(lab_centers[i] - lab_centers[j]))
        for i in range(k)
        for j in range(i + 1, k)
    )
    if min_pair_de < 20.0:
        return []

    min_sub_px = max(350, int(plate_area_px * 0.045))
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    candidates: list[FoodRegion] = []
    next_id = 1

    flat_labels = labels.ravel()
    for cid in range(k):
        cmask = np.zeros((h, w), dtype=np.uint8)
        sel = flat_labels == cid
        cmask[ys[sel], xs[sel]] = 255
        cmask = cv2.morphologyEx(cmask, cv2.MORPH_OPEN, k7)
        cmask = cv2.morphologyEx(cmask, cv2.MORPH_CLOSE, k7)
        sub_regs = _extract_regions_from_mask(
            cmask,
            cm2_per_px2=cm2_per_px2,
            min_region_px=min_sub_px,
            source="lab_spatial_kmeans",
            start_id=next_id,
        )
        for sr in sub_regs:
            sr.region_id = next_id
            next_id += 1
            candidates.append(sr)

    return candidates if len(candidates) >= 2 else []


def render_labeled_regions(
    enhanced_bgr: np.ndarray,
    plate_mask: np.ndarray,
    items: list[dict],
) -> tuple[np.ndarray, np.ndarray]:
    """Final yemek öğelerini renkli maskeler ve Türkçe etiketlerle görselleştirir."""
    mask_overlay = enhanced_bgr.copy()
    contour_vis = enhanced_bgr.copy()
    mask_overlay[plate_mask == 0] = (mask_overlay[plate_mask == 0] * 0.45).astype(np.uint8)

    for idx, item in enumerate(items):
        color = REGION_PALETTE_BGR[idx % len(REGION_PALETTE_BGR)]
        reg_mask = item["_mask"]
        tint = np.zeros_like(enhanced_bgr)
        tint[:, :] = color
        mbool = reg_mask > 0
        mask_overlay[mbool] = cv2.addWeighted(enhanced_bgr, 0.50, tint, 0.50, 0)[mbool]

        contours, _ = cv2.findContours(reg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(contour_vis, contours, -1, color, 2)
        x, y, bw, bh = item["bbox"]
        cv2.rectangle(contour_vis, (x, y), (x + bw, y + bh), color, 2)

        tag = f"#{idx + 1} {item['display_name_tr']} ({item['estimated_kcal']} kcal)"
        ty = max(22, y - 8)
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
        cv2.rectangle(contour_vis, (x, ty - th - 6), (min(contour_vis.shape[1] - 2, x + tw + 10), ty + 4), color, -1)
        cv2.putText(contour_vis, tag, (x + 5, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (15, 23, 42), 2, cv2.LINE_AA)

    return mask_overlay, contour_vis


def segment_food(
    enhanced_bgr: np.ndarray,
    lab: np.ndarray,
    hsv: np.ndarray,
    plate_mask: np.ndarray,
    cm2_per_px2: float,
    yolo_weights_path: str | Path | None = None,
    is_tray: bool = False,
    multi_food: bool = True,
) -> SegmentationResult:
    """Tabak veya tabldot tepsisi içindeki yemek bölgelerini segmente eder."""
    h, w = plate_mask.shape
    plate_area_px = max(1, int(np.sum(plate_mask > 0)))

    classical_mask = _classical_food_mask(enhanced_bgr, lab, hsv, plate_mask, is_tray=is_tray)
    yolo_masks, yolo_dets = _try_yolo_segmentation(enhanced_bgr, yolo_weights_path)
    yolo_food_dets = [d for d in yolo_dets if d["coco_class"] != "bowl"]

    min_region_px = max(220, int(plate_area_px * 0.025))
    regions: list[FoodRegion] = []

    # Tepside birden fazla kase/tabak varsa her kaseyi ayrı yemek bölgesi olarak çıkar
    if multi_food and len(yolo_masks) >= 2:
        method_used = "hybrid_yolo_multi_bowl_plus_grabcut"
        k_rim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        min_bowl_px = max(180, int(plate_area_px * 0.014))
        occupied = np.zeros((h, w), dtype=np.uint8)
        for idx, (ym, det) in enumerate(zip(yolo_masks, yolo_dets)):
            ym_in = cv2.bitwise_and(ym, plate_mask)
            if det["coco_class"] == "bowl":
                inner_bowl = cv2.erode(ym_in, k_rim)
                if np.sum(inner_bowl > 0) > min_bowl_px:
                    ym_in = inner_bowl
            ym_in = cv2.subtract(ym_in, occupied)
            area_px = int(np.sum(ym_in > 0))
            if area_px < min_bowl_px:
                continue
            occupied = cv2.bitwise_or(occupied, ym_in)
            sub = _extract_regions_from_mask(
                ym_in,
                cm2_per_px2=cm2_per_px2,
                min_region_px=min_bowl_px,
                source=method_used,
                yolo_dets=[det] if det["coco_class"] != "bowl" else None,
                start_id=len(regions) + 1,
            )
            if sub:
                # Kase içindeki en büyük bileşeni tek öğe olarak ekle
                largest = max(sub, key=lambda r: r.area_px)
                largest.region_id = len(regions) + 1
                regions.append(largest)
        food_mask = occupied
        if len(regions) == 0:
            food_mask = classical_mask
            method_used = "classical_grabcut_lab_otsu"
    elif yolo_masks:
        classical_area = int(np.sum(classical_mask > 0))
        combined_yolo = np.zeros((h, w), dtype=np.uint8)
        bowl_union = np.zeros((h, w), dtype=np.uint8)
        for ym, det in zip(yolo_masks, yolo_dets):
            if det["coco_class"] == "bowl":
                if det["confidence"] >= 0.45:
                    bowl_union = cv2.bitwise_or(bowl_union, ym)
            else:
                ym_area = int(np.sum(ym > 0))
                if det["confidence"] >= 0.45 or ym_area >= max(plate_area_px * 0.22, int(classical_area * 0.40)):
                    combined_yolo = cv2.bitwise_or(combined_yolo, ym)

        yolo_area = int(np.sum(combined_yolo > 0))
        min_valid_yolo = (
            max(int(plate_area_px * 0.14), int(classical_area * 0.35))
            if classical_area >= plate_area_px * 0.12
            else int(plate_area_px * 0.05)
        )
        if yolo_area >= min_valid_yolo:
            food_mask = combined_yolo
            method_used = "hybrid_yolo_seg_plus_grabcut"
        elif np.sum(bowl_union > 0) > 0:
            inner_bowl = cv2.erode(bowl_union, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
            if np.sum(inner_bowl > 0) < plate_area_px * 0.15:
                inner_bowl = bowl_union
            # Eğer Hough tabak maskesi kaymışsa (kase Hough sınırını >%15 aşıyorsa), klasik maskeyi tam kase içinde yeniden çalıştır
            overlap_px = int(np.sum(cv2.bitwise_and(inner_bowl, plate_mask) > 0))
            bowl_candidate = (
                _classical_food_mask(enhanced_bgr, lab, hsv, inner_bowl, is_tray=False)
                if int(np.sum(inner_bowl > 0)) > int(overlap_px * 1.15)
                else cv2.bitwise_and(classical_mask, inner_bowl)
            )
            if np.sum(bowl_candidate > 0) >= int(np.sum(inner_bowl > 0) * 0.35):
                food_mask = bowl_candidate
                method_used = "hybrid_bowl_plus_grabcut"
            else:
                food_mask = inner_bowl
                method_used = "hybrid_yolo_bowl_seg"
        else:
            food_mask = classical_mask
            method_used = "classical_grabcut_lab_otsu"
    else:
        food_mask = classical_mask
        method_used = "classical_grabcut_lab_otsu"

    if not regions:
        regions = _extract_regions_from_mask(
            food_mask,
            cm2_per_px2=cm2_per_px2,
            min_region_px=min_region_px,
            source=method_used,
            yolo_dets=yolo_food_dets,
        )

    cleaned_mask = np.zeros((h, w), dtype=np.uint8)
    for r in regions:
        cleaned_mask = cv2.bitwise_or(cleaned_mask, r.mask)

    if len(regions) == 0:
        fallback_mask = cv2.erode(plate_mask, np.ones((35, 35), np.uint8))
        if np.sum(fallback_mask > 0) == 0:
            fallback_mask = plate_mask.copy()
        cleaned_mask = fallback_mask
        regions = _extract_regions_from_mask(
            cleaned_mask,
            cm2_per_px2=cm2_per_px2,
            min_region_px=50,
            source="fallback_plate_roi",
        )

    # Karma tabak modu: tek büyük birleşik bölge varsa LAB+uzamsal K-Means ile bölme adayları üret
    kmeans_candidates: list[FoodRegion] = []
    if multi_food and len(regions) == 1 and (regions[0].area_px / float(plate_area_px)) >= 0.28:
        kmeans_candidates = _split_touching_foods_kmeans(
            cleaned_mask,
            lab=lab,
            cm2_per_px2=cm2_per_px2,
            plate_area_px=plate_area_px,
            k=3,
        )

    total_area_px = int(np.sum(cleaned_mask > 0))
    total_area_cm2 = total_area_px * cm2_per_px2
    plate_fill_ratio = min(1.0, total_area_px / float(plate_area_px))

    # Varsayılan ön görselleştirme (analyzer final etiketli versiyonla günceller)
    mask_overlay = enhanced_bgr.copy()
    green_tint = np.zeros_like(enhanced_bgr)
    green_tint[:, :] = (46, 204, 113)
    mask_bool = cleaned_mask > 0
    mask_overlay[mask_bool] = cv2.addWeighted(enhanced_bgr, 0.52, green_tint, 0.48, 0)[mask_bool]
    mask_overlay[plate_mask == 0] = (mask_overlay[plate_mask == 0] * 0.45).astype(np.uint8)

    contour_vis = enhanced_bgr.copy()
    for idx, reg in enumerate(regions):
        color = REGION_PALETTE_BGR[idx % len(REGION_PALETTE_BGR)]
        cnts, _ = cv2.findContours(reg.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(contour_vis, cnts, -1, color, 2)
        x, y, bw, bh = reg.bbox
        cv2.rectangle(contour_vis, (x, y), (x + bw, y + bh), color, 1)

    # HSV doygunluk ve Sobel doku haritaları (kapsamlı görüntü işleme görünümü için)
    hsv_heatmap = cv2.applyColorMap(hsv[:, :, 1], cv2.COLORMAP_TURBO)
    l_ch = lab[:, :, 0]
    gx = cv2.Sobel(l_ch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(l_ch, cv2.CV_32F, 0, 1, ksize=3)
    grad_norm = cv2.normalize(cv2.magnitude(gx, gy), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    sobel_texture = cv2.applyColorMap(grad_norm, cv2.COLORMAP_INFERNO)

    return SegmentationResult(
        food_mask=cleaned_mask,
        total_area_px=total_area_px,
        total_area_cm2=round(total_area_cm2, 2),
        plate_area_px=plate_area_px,
        plate_fill_ratio=round(plate_fill_ratio, 3),
        method_used=method_used,
        regions=regions,
        kmeans_split_candidates=kmeans_candidates,
        yolo_detections=yolo_food_dets,
        mask_overlay_bgr=mask_overlay,
        contour_vis_bgr=contour_vis,
        hsv_heatmap_bgr=hsv_heatmap,
        sobel_texture_bgr=sobel_texture,
    )


def _draw_seam_profile(col_energy: np.ndarray, row_energy: np.ndarray, best_cx: int, best_ry: int) -> np.ndarray:
    """4-Bölüm ayraç çizgilerinin (split_x, split_y) minimum-enerji eğrisini görselleştirir."""
    w, h = 480, 260
    canvas = np.full((h, w, 3), (22, 27, 42), dtype=np.uint8)
    for gy in (55, 110, 165, 215):
        cv2.line(canvas, (20, gy), (w - 15, gy), (42, 52, 74), 1)

    def _plot(arr: np.ndarray, color: tuple[int, int, int], best_idx: int):
        if len(arr) < 2:
            return
        mn, mx = float(arr.min()), float(arr.max())
        rng = max(1e-5, mx - mn)
        pts = []
        for i, val in enumerate(arr):
            x = 20 + int((i / max(1, len(arr) - 1)) * (w - 40))
            y = h - 32 - int(((float(val) - mn) / rng) * (h - 72))
            pts.append((x, y))
        cv2.polylines(canvas, [np.array(pts, np.int32)], False, color, 2, cv2.LINE_AA)
        bx = 20 + int((best_idx / max(1, len(arr) - 1)) * (w - 40))
        cv2.line(canvas, (bx, 34), (bx, h - 28), color, 1, cv2.LINE_AA)

    _plot(col_energy, (56, 189, 248), best_cx)
    _plot(row_energy, (250, 204, 21), best_ry)
    cv2.putText(canvas, "Bolme Ayirici Enerji Profili: X (Mavi) & Y (Sari)", (16, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 236, 245), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Minimum enerji noktalari ayirici cizgiyi belirler", (16, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (148, 163, 184), 1, cv2.LINE_AA)
    return canvas


def segment_four_compartments(
    enhanced_bgr: np.ndarray,
    lab: np.ndarray,
    hsv: np.ndarray,
    plate_mask: np.ndarray,
    global_food_mask: np.ndarray,
    cm2_per_px2: float,
) -> tuple[list[CompartmentZone], np.ndarray, np.ndarray]:
    """Tabağı/tepsiyi minimum-enerji ayraç çizgileriyle 4 bağımsız bölmeye ayırır.

    Her bölmenin içinde yerel renk/doku segmentasyonu çalıştırarak
    diğer bölmelerdeki yemeklerin eşik değerini ve sınıflandırmayı bozmasını engeller.
    """
    h, w = plate_mask.shape
    ys, xs = np.where(plate_mask > 0)
    if len(xs) == 0:
        tx1, ty1, tx2, ty2 = 0, 0, w, h
    else:
        tx1, ty1, tx2, ty2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

    tw = max(40, tx2 - tx1)
    th = max(40, ty2 - ty1)

    # Ayraç çizgisi enerjisi: düşük yemek doluluğu + düşük doygunluklu bölme kenarı ödülü
    fg_bin = (global_food_mask > 0).astype(np.float32)
    low_sat = (hsv[:, :, 1] <= 42).astype(np.float32)
    edges = (cv2.Canny(cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2GRAY), 40, 120) > 0).astype(np.float32)
    divider_cue = low_sat * (0.4 + 0.6 * edges)

    vx_start, vx_end = tx1 + int(tw * 0.36), tx1 + int(tw * 0.64)
    hy_start, hy_end = ty1 + int(th * 0.36), ty1 + int(th * 0.64)

    # Dikey ve yatay projeksiyon profilleri üzerinden en temiz bölme çizgisini bul
    col_fg = fg_bin[ty1:ty2, vx_start:vx_end].mean(axis=0)
    col_div = divider_cue[ty1:ty2, vx_start:vx_end].mean(axis=0)
    col_center_bias = np.abs(np.linspace(-1.0, 1.0, max(1, vx_end - vx_start))) * 0.08
    col_energy = col_fg - 0.35 * col_div + col_center_bias
    best_cx = int(np.argmin(col_energy))
    split_x = vx_start + best_cx

    row_fg = fg_bin[hy_start:hy_end, tx1:tx2].mean(axis=1)
    row_div = divider_cue[hy_start:hy_end, tx1:tx2].mean(axis=1)
    row_center_bias = np.abs(np.linspace(-1.0, 1.0, max(1, hy_end - hy_start))) * 0.08
    row_energy = row_fg - 0.35 * row_div + row_center_bias
    best_ry = int(np.argmin(row_energy))
    split_y = hy_start + best_ry
    profile_vis = _draw_seam_profile(col_energy, row_energy, best_cx, best_ry)

    specs = [
        (1, "1. Bölüm (Sol Üst)", (tx1, ty1, split_x, split_y)),
        (2, "2. Bölüm (Sağ Üst)", (split_x, ty1, tx2, split_y)),
        (3, "3. Bölüm (Sol Alt)", (tx1, split_y, split_x, ty2)),
        (4, "4. Bölüm (Sağ Alt)", (split_x, split_y, tx2, ty2)),
    ]

    zones: list[CompartmentZone] = []
    grid_vis = enhanced_bgr.copy()
    cv2.rectangle(grid_vis, (tx1, ty1), (tx2, ty2), (56, 189, 248), 2)
    cv2.line(grid_vis, (split_x, ty1), (split_x, ty2), (250, 204, 21), 3)
    cv2.line(grid_vis, (tx1, split_y), (tx2, split_y), (250, 204, 21), 3)

    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    for zid, title, (x1, y1, x2, y2) in specs:
        zw, zh = max(1, x2 - x1), max(1, y2 - y1)
        # Bölme çerçevesini %3 içeriden al ki bölme kenarları kırpıma sızmasın
        pad_x = max(2, int(zw * 0.03))
        pad_y = max(2, int(zh * 0.03))
        cx1, cy1 = min(x2 - 4, x1 + pad_x), min(y2 - 4, y1 + pad_y)
        cx2, cy2 = max(cx1 + 4, x2 - pad_x), max(cy1 + 4, y2 - pad_y)

        zone_mask_full = np.zeros((h, w), dtype=np.uint8)
        cv2.rectangle(zone_mask_full, (cx1, cy1), (cx2, cy2), 255, -1)
        zone_mask_full = cv2.bitwise_and(zone_mask_full, plate_mask)
        zone_plate_px = max(1, int(np.sum(zone_mask_full > 0)))

        # Bölme içi yerel segmentasyon + global maske birleşimi
        local_fg = _classical_food_mask(enhanced_bgr, lab, hsv, zone_mask_full, is_tray=True)
        global_in_zone = cv2.bitwise_and(global_food_mask, zone_mask_full)
        combined = cv2.bitwise_or(local_fg, global_in_zone)
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, k5)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k9)

        area_px = int(np.sum(combined > 0))
        fill_ratio = area_px / float(zone_plate_px)
        is_empty = fill_ratio < 0.08 or area_px < 250

        crop = enhanced_bgr[cy1:cy2, cx1:cx2].copy()
        zones.append(
            CompartmentZone(
                zone_id=zid,
                zone_title=title,
                bbox=(cx1, cy1, cx2 - cx1, cy2 - cy1),
                food_mask=combined,
                crop_bgr=crop,
                area_px=area_px,
                area_cm2=round(area_px * cm2_per_px2, 2),
                fill_ratio=round(fill_ratio, 3),
                is_empty=is_empty,
            )
        )

        color = REGION_PALETTE_BGR[(zid - 1) % len(REGION_PALETTE_BGR)]
        cv2.putText(
            grid_vis,
            f"Bolum {zid}",
            (cx1 + 8, cy1 + 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            color,
            2,
            cv2.LINE_AA,
        )

    return zones, grid_vis, profile_vis

"""Tabak / yemekhane tepsisi (tabldot) tespiti ve piksel-santimetre kalibrasyon modülü.

Amaç:
2D yemek görüntüsünden piksel alanını gerçek fiziksel alana (cm^2) dönüştürmek.
Desteklenen kap geometrileri:
1. Dairesel Tabak -> Canny + Hough Circle Transform
2. Perspektif Açılı Tabak -> Kontur + Elips Uydurma (cv2.fitEllipse)
3. Yemekhane Tepsisi / Tabldot -> Dikdörtgen Kontur / MinAreaRect Tespiti
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import cv2
import numpy as np


@dataclass
class CalibrationResult:
    """Tabak veya tepsi kalibrasyon çıktıları."""

    plate_detected: bool
    is_tray: bool
    method: str
    reference_diameter_cm: float
    detected_diameter_px: float
    px_per_cm: float
    cm2_per_px2: float
    center_xy: tuple[int, int]
    axes_px: tuple[int, int]
    angle_deg: float
    plate_mask: np.ndarray
    edges_vis: np.ndarray
    overlay_bgr: np.ndarray
    confidence: float


def _score_circle_candidate(
    cx: float,
    cy: float,
    r: float,
    edges: np.ndarray,
    img_h: int,
    img_w: int,
) -> float:
    """Aday çemberi kenar desteği ve merkeze yakınlık açısından puanlar."""
    min_dim = min(img_h, img_w)
    if r < min_dim * 0.18 or r > min_dim * 0.58:
        return -1.0

    angles = np.linspace(0, 2 * math.pi, 72, endpoint=False)
    xs = np.round(cx + r * np.cos(angles)).astype(int)
    ys = np.round(cy + r * np.sin(angles)).astype(int)
    valid = (xs >= 0) & (xs < img_w) & (ys >= 0) & (ys < img_h)
    if np.sum(valid) < 40:
        return -1.0

    dilated_edges = cv2.dilate(edges, np.ones((5, 5), np.uint8))
    edge_support = float(np.mean(dilated_edges[ys[valid], xs[valid]] > 0))
    dist_center = math.hypot(cx - img_w / 2.0, cy - img_h / 2.0) / max(1.0, math.hypot(img_w / 2.0, img_h / 2.0))
    centrality = max(0.0, 1.0 - dist_center)
    size_score = min(1.0, (2.0 * r) / (0.85 * min_dim))
    return 0.55 * edge_support + 0.25 * centrality + 0.20 * size_score


def _detect_via_hough(gray: np.ndarray, edges: np.ndarray) -> tuple[tuple[int, int], int, float] | None:
    """Hough Circle Transform ile en iyi tabak çemberini bulur."""
    h, w = gray.shape
    min_dim = min(h, w)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2.0)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=int(min_dim * 0.25),
        param1=90,
        param2=38,
        minRadius=int(min_dim * 0.20),
        maxRadius=int(min_dim * 0.55),
    )
    if circles is None:
        return None

    best_score = -1.0
    best_circle = None
    for c in circles[0]:
        cx, cy, r = float(c[0]), float(c[1]), float(c[2])
        score = _score_circle_candidate(cx, cy, r, edges, h, w)
        if score > best_score:
            best_score = score
            best_circle = ((int(round(cx)), int(round(cy))), int(round(r)), score)

    if best_circle is not None and best_circle[2] >= 0.35:
        return best_circle
    return None


def _detect_via_ellipse(edges: np.ndarray) -> tuple[tuple[int, int], tuple[int, int], float, float] | None:
    """Perspektif açılı tabaklar için Canny kenarlarından kontur + elips uydurma."""
    h, w = edges.shape
    img_area = float(h * w)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_score = -1.0
    best_ellipse = None
    for cnt in contours:
        if len(cnt) < 25:
            continue
        area = cv2.contourArea(cnt)
        if area < img_area * 0.14 or area > img_area * 0.92:
            continue

        ellipse = cv2.fitEllipse(cnt)
        (cx, cy), (ma, mi), angle = ellipse
        major = max(ma, mi)
        minor = min(ma, mi)
        if minor <= 10 or major > max(h, w) * 1.15:
            continue

        aspect = minor / major
        if aspect < 0.45:
            continue

        ellipse_area = math.pi * (major / 2.0) * (minor / 2.0)
        solidity_ratio = min(area, ellipse_area) / max(area, ellipse_area, 1.0)
        dist_center = math.hypot(cx - w / 2.0, cy - h / 2.0) / max(1.0, math.hypot(w / 2.0, h / 2.0))
        score = 0.45 * solidity_ratio + 0.35 * aspect + 0.20 * max(0.0, 1.0 - dist_center)

        if score > best_score:
            best_score = score
            best_ellipse = (
                (int(round(cx)), int(round(cy))),
                (int(round(major)), int(round(minor))),
                float(angle),
                float(score),
            )

    if best_ellipse is not None and best_ellipse[3] >= 0.50:
        return best_ellipse
    return None


def _detect_rectangular_tray(edges: np.ndarray) -> tuple[np.ndarray, tuple[int, int], tuple[int, int], float, float] | None:
    """Dikdörtgen yemekhane tepsisi / tabldot konturunu tespit eder."""
    h, w = edges.shape
    img_area = float(h * w)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_score = -1.0
    best_tray = None
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < img_area * 0.22 or area > img_area * 0.95:
            continue

        rect = cv2.minAreaRect(cnt)
        (cx, cy), (rw, rh), angle = rect
        long_side = max(rw, rh)
        short_side = min(rw, rh)
        if short_side < 40:
            continue

        rect_area = rw * rh
        rectangularity = area / max(1.0, rect_area)
        aspect = short_side / max(1.0, long_side)
        # Tabldot/tepsi genelde 1.15 - 1.85 en-boy oranına ve yüksek dikdörtgenliğe sahiptir
        if rectangularity < 0.72 or aspect < 0.48:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        corner_bonus = 0.15 if 4 <= len(approx) <= 6 else 0.0
        dist_center = math.hypot(cx - w / 2.0, cy - h / 2.0) / max(1.0, math.hypot(w / 2.0, h / 2.0))
        score = 0.55 * rectangularity + 0.30 * max(0.0, 1.0 - dist_center) + corner_bonus

        if score > best_score:
            best_score = score
            box = cv2.boxPoints(rect)
            best_tray = (
                np.int32(box),
                (int(round(cx)), int(round(cy))),
                (int(round(long_side)), int(round(short_side))),
                float(angle),
                float(score),
            )

    if best_tray is not None and best_tray[4] >= 0.62:
        return best_tray
    return None


def calibrate_plate(
    enhanced_bgr: np.ndarray,
    gray: np.ndarray,
    reference_plate_cm: float = 26.0,
    container_type: str = "auto",
) -> CalibrationResult:
    """Tabak veya yemekhane tepsisi sınırını tespit eder ve px -> cm ölçeğini hesaplar."""
    h, w = gray.shape
    min_dim = min(h, w)

    med = float(np.median(gray))
    low_t = int(max(20, 0.5 * med))
    high_t = int(min(220, max(60, 1.33 * med)))
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)
    edges = cv2.Canny(blurred, low_t, high_t)

    plate_mask = np.zeros((h, w), dtype=np.uint8)
    overlay = enhanced_bgr.copy()
    is_tray = False

    # Tepsi modu istenmişse önce dikdörtgen tabldot ara
    tray_res = _detect_rectangular_tray(edges) if container_type in ("tray", "auto") else None
    hough_res = _detect_via_hough(gray, edges) if container_type in ("plate", "auto") else None
    ellipse_res = _detect_via_ellipse(edges) if container_type in ("plate", "auto") else None

    # Eğik açıdaki eliptik tabaklarda Hough tabağın yarısına veya iç halkaya kaymışsa,
    # onu >= %22 aşan ve daha yüksek güvenli merkezî elipsi (fitEllipse) tercih et.
    prefer_ellipse = bool(
        ellipse_res is not None
        and hough_res is not None
        and ellipse_res[1][0] > (2.0 * hough_res[1]) * 1.22
        and ellipse_res[3] >= hough_res[2]
    )

    # Tepsi modu istenmişse önce dikdörtgen tabldot ara; bulunamazsa tek kase elipsine düşme
    use_tray = False
    if container_type == "tray":
        use_tray = True
    elif container_type == "auto" and tray_res is not None and hough_res is None:
        use_tray = True

    if use_tray and tray_res is not None:
        box, (cx, cy), (long_s, short_s), angle_deg, conf = tray_res
        shrink_box = np.int32((box - np.array([cx, cy])) * 0.94 + np.array([cx, cy]))
        cv2.fillPoly(plate_mask, [shrink_box], 255)
        cv2.drawContours(overlay, [box], 0, (56, 189, 248), 3)
        cv2.circle(overlay, (cx, cy), 5, (56, 189, 248), -1)
        eff_ref_cm = max(reference_plate_cm, 34.0) if container_type == "auto" else reference_plate_cm
        diameter_px = float(long_s)
        reference_plate_cm = eff_ref_cm
        method = "tray_rectangle"
        axes_px = (long_s, short_s)
        is_tray = True
        plate_detected = True
    elif use_tray:
        cx, cy = w // 2, h // 2
        pad_x, pad_y = int(w * 0.04), int(h * 0.04)
        cv2.rectangle(plate_mask, (pad_x, pad_y), (w - pad_x, h - pad_y), 255, -1)
        cv2.rectangle(overlay, (pad_x, pad_y), (w - pad_x, h - pad_y), (56, 189, 248), 3)
        diameter_px = float(w - 2 * pad_x)
        method = "tray_frame"
        axes_px = (w - 2 * pad_x, h - 2 * pad_y)
        angle_deg = 0.0
        conf = 0.65
        is_tray = True
        plate_detected = True
    elif hough_res is not None and not prefer_ellipse:
        (cx, cy), r, conf = hough_res
        diameter_px = float(2 * r)
        cv2.circle(plate_mask, (cx, cy), int(r * 0.94), 255, -1)
        cv2.circle(overlay, (cx, cy), r, (0, 230, 118), 3)
        cv2.circle(overlay, (cx, cy), 5, (0, 230, 118), -1)
        method = "hough_circle"
        axes_px = (int(diameter_px), int(diameter_px))
        angle_deg = 0.0
        plate_detected = True
    else:
        if ellipse_res is not None:
            (cx, cy), (major, minor), angle_deg, conf = ellipse_res
            diameter_px = float(major)
            cv2.ellipse(plate_mask, ((cx, cy), (int(major * 0.94), int(minor * 0.94)), angle_deg), 255, -1)
            cv2.ellipse(overlay, ((cx, cy), (major, minor), angle_deg), (255, 193, 7), 3)
            cv2.circle(overlay, (cx, cy), 5, (255, 193, 7), -1)
            method = "ellipse_fit"
            axes_px = (int(major), int(minor))
            plate_detected = True
        else:
            cx, cy = w // 2, h // 2
            if container_type == "tray":
                pad_x, pad_y = int(w * 0.06), int(h * 0.06)
                cv2.rectangle(plate_mask, (pad_x, pad_y), (w - pad_x, h - pad_y), 255, -1)
                cv2.rectangle(overlay, (pad_x, pad_y), (w - pad_x, h - pad_y), (56, 189, 248), 2)
                diameter_px = float(w - 2 * pad_x)
                method = "fallback_tray_frame"
                is_tray = True
                axes_px = (w - 2 * pad_x, h - 2 * pad_y)
            else:
                r = int(min_dim * 0.38)
                diameter_px = float(2 * r)
                cv2.circle(plate_mask, (cx, cy), r, 255, -1)
                cv2.circle(overlay, (cx, cy), r, (80, 140, 255), 2, lineType=cv2.LINE_AA)
                method = "fallback_frame"
                axes_px = (int(diameter_px), int(diameter_px))
            angle_deg = 0.0
            conf = 0.30
            plate_detected = False

    px_per_cm = max(1.0, diameter_px / max(10.0, reference_plate_cm))
    cm2_per_px2 = 1.0 / (px_per_cm ** 2)

    label = f"{method} | {diameter_px:.0f}px = {reference_plate_cm:.0f}cm ({px_per_cm:.1f} px/cm)"
    cv2.putText(overlay, label, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(overlay, label, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (20, 20, 20), 1, cv2.LINE_AA)

    edges_vis = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    return CalibrationResult(
        plate_detected=plate_detected,
        is_tray=is_tray,
        method=method,
        reference_diameter_cm=float(reference_plate_cm),
        detected_diameter_px=round(diameter_px, 2),
        px_per_cm=round(px_per_cm, 3),
        cm2_per_px2=cm2_per_px2,
        center_xy=(cx, cy),
        axes_px=(int(axes_px[0]), int(axes_px[1])),
        angle_deg=round(angle_deg, 2),
        plate_mask=plate_mask,
        edges_vis=edges_vis,
        overlay_bgr=overlay,
        confidence=round(float(conf), 3),
    )

"""Ön işleme ve aydınlatma normalizasyonu modülü.

Klasik görüntü işleme teknikleri:
1. En-boy oranını koruyarak yeniden boyutlandırma (Resize)
2. Kenar koruyucu gürültü azaltma (Bilateral Filter)
3. CIE LAB renk uzayında L (parlaklık) kanalına CLAHE uygulaması
4. HSV renk uzayı dönüşümü ve görüntü kalite metrikleri (Laplacian keskinlik, parlaklık)
"""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class PreprocessResult:
    """Ön işleme adımlarının çıktıları ve sayısal kalite metrikleri."""

    original_bgr: np.ndarray
    denoised_bgr: np.ndarray
    enhanced_bgr: np.ndarray
    hsv: np.ndarray
    lab: np.ndarray
    gray: np.ndarray
    scale_factor: float
    metrics: dict
    histogram_vis_bgr: np.ndarray = None


def _draw_clahe_histogram(before_gray: np.ndarray, after_gray: np.ndarray) -> np.ndarray:
    """CLAHE öncesi ve sonrası parlaklık dağılımını OpenCV grafiği olarak çizer."""
    w, h = 480, 260
    canvas = np.full((h, w, 3), (22, 27, 42), dtype=np.uint8)
    hist_b = cv2.calcHist([before_gray], [0], None, [64], [0, 256]).ravel()
    hist_a = cv2.calcHist([after_gray], [0], None, [64], [0, 256]).ravel()
    max_v = max(float(hist_b.max()), float(hist_a.max()), 1.0)

    # Grid çizgileri
    for gy in (50, 100, 150, 200):
        cv2.line(canvas, (20, gy), (w - 15, gy), (42, 52, 74), 1)

    pts_b, pts_a = [], []
    for i in range(64):
        x = 20 + int((i / 63.0) * (w - 40))
        yb = h - 32 - int((hist_b[i] / max_v) * (h - 68))
        ya = h - 32 - int((hist_a[i] / max_v) * (h - 68))
        pts_b.append((x, yb))
        pts_a.append((x, ya))

    cv2.polylines(canvas, [np.array(pts_b, np.int32)], False, (100, 130, 255), 2, cv2.LINE_AA)
    cv2.polylines(canvas, [np.array(pts_a, np.int32)], False, (110, 231, 183), 2, cv2.LINE_AA)
    cv2.putText(canvas, "L-Kanali Histogram: Ham (Kirmizi) vs CLAHE (Yesil)", (18, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (230, 236, 245), 1, cv2.LINE_AA)
    cv2.putText(canvas, "0 (Koyu)", (18, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (148, 163, 184), 1, cv2.LINE_AA)
    cv2.putText(canvas, "255 (Parlak)", (w - 105, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (148, 163, 184), 1, cv2.LINE_AA)
    return canvas


def resize_keep_aspect(image_bgr: np.ndarray, max_side: int = 720) -> tuple[np.ndarray, float]:
    """En-boy oranını koruyarak görüntüyü maksimum kenara göre ölçekler."""
    h, w = image_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image_bgr.copy(), 1.0

    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def apply_clahe_lab(image_bgr: np.ndarray, clip_limit: float = 2.2, tile_grid: tuple[int, int] = (8, 8)) -> tuple[np.ndarray, np.ndarray]:
    """Renk tonlarını bozmadan aydınlatmayı dengelemek için LAB uzayının L kanalına CLAHE uygular."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_enhanced = clahe.apply(l_ch)
    lab_enhanced = cv2.merge([l_enhanced, a_ch, b_ch])
    enhanced_bgr = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
    return enhanced_bgr, lab_enhanced


def compute_image_metrics(gray: np.ndarray, hsv: np.ndarray) -> dict:
    """Görüntünün parlaklık, kontrast ve keskinlik (Laplacian varyansı) metriklerini hesaplar."""
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(np.mean(gray))
    rms_contrast = float(np.std(gray))
    mean_saturation = float(np.mean(hsv[:, :, 1]))
    return {
        "width": int(gray.shape[1]),
        "height": int(gray.shape[0]),
        "mean_brightness": round(mean_brightness, 2),
        "rms_contrast": round(rms_contrast, 2),
        "sharpness_laplacian": round(lap_var, 2),
        "mean_saturation": round(mean_saturation, 2),
    }


def preprocess_image(image_bgr: np.ndarray, max_side: int = 720) -> PreprocessResult:
    """Tam ön işleme hattını çalıştırır."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Geçersiz veya boş görüntü verildi.")

    resized, scale_factor = resize_keep_aspect(image_bgr, max_side=max_side)
    # Bilateral filtre: düz yüzeylerdeki sensör gürültüsünü azaltırken tabak ve yemek kenarlarını korur.
    denoised = cv2.bilateralFilter(resized, d=7, sigmaColor=50, sigmaSpace=50)
    before_gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
    enhanced_bgr, lab_enhanced = apply_clahe_lab(denoised)
    hsv = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2GRAY)
    metrics = compute_image_metrics(gray, hsv)
    hist_vis = _draw_clahe_histogram(before_gray, gray)

    return PreprocessResult(
        original_bgr=resized,
        denoised_bgr=denoised,
        enhanced_bgr=enhanced_bgr,
        hsv=hsv,
        lab=lab_enhanced,
        gray=gray,
        scale_factor=scale_factor,
        metrics=metrics,
        histogram_vis_bgr=hist_vis,
    )

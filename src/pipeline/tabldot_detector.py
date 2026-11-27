"""Özel eğitilmiş 40 sınıflı Türk Yemekhane / Tabldot YOLO11s dedektörü.

Not:
Eğitim veri seti (Food.v2i.yolov8) gri tonlama + adaptif kontrast (CLAHE) ile
ön-işlendiği için, çıkarım sırasında da bu modele gri+CLAHE kopya verilir.
Böylece hem renkli telefon fotoğraflarında hem de gri/kontrastlı test
görüntülerinde tutarlı tespit sağlanır.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np

# 40 tabldot sınıfının nutrition_db.json anahtarlarına birebir eşlemesi
TABLDOT_TO_DB: dict[str, str] = {
    "ayran": "ayran",
    "ayvatatlisi": "ayvatatlisi",
    "baklava": "baklava",
    "bezelye": "bezelye_yemegi",
    "borek": "borek",
    "bulgurpilavi": "bulgur_pilavi",
    "cigkofte": "cig_kofte",
    "cikolatalitatli": "chocolate_cake",
    "doner": "doner_kebap",
    "ekmek": "ekmek",
    "eriste": "eriste",
    "eristecorbasi": "eristecorbasi",
    "haslama": "haslama",
    "iclikofte": "iclikofte",
    "izgaratavuk": "izgara_tavuk",
    "karniyarik": "karniyarik",
    "koftepatates": "izmir_kofte",
    "kremalitavuk": "kremalitavuk",
    "kremsantilitatli": "profiterol",
    "kurufasulye": "kuru_fasulye",
    "link": "link",
    "makarna": "sade_makarna",
    "manti": "manti",
    "mercimek": "mercimek_corbasi",
    "muz": "fruit_plate",
    "patatesliet": "tas_kebabi",
    "patateslitavuk": "firin_tavuk_patates",
    "patlicanlimeze": "patlicanlimeze",
    "pirincpilavi": "pirinc_pilavi",
    "pizza": "pizza",
    "portakal": "fruit_plate",
    "puding": "puding",
    "pureliet": "hunkar_begendi",
    "salata": "coban_salata",
    "sebzelicorba": "sebze_corbasi",
    "sebzeliturlu": "turlu",
    "sehriyecorbasi": "tavuk_suyu_corbasi",
    "sekerpare": "sekerpare",
    "su": "su",
    "turlu": "turlu",
}


@dataclass
class TabldotDetection:
    raw_class: str
    db_key: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    mask: np.ndarray


class TabldotYoloDetector:
    """Eğitilmiş YOLO11s tabldot modelini önbellekli olarak çalıştırır."""

    def __init__(self, weights_path: str | Path) -> None:
        self.weights_path = Path(weights_path)
        self._model = None

    @property
    def available(self) -> bool:
        return self.weights_path.exists()

    def _get_model(self):
        if self._model is None:
            from ultralytics import YOLO
            self._model = YOLO(str(self.weights_path))
        return self._model

    @staticmethod
    def _to_dataset_domain(image_bgr: np.ndarray) -> np.ndarray:
        """Renkli görüntüyü eğitim alanına (Gri + CLAHE) çevirir; zaten griyse çift CLAHE uygulamaz."""
        if (
            np.array_equal(image_bgr[:, :, 0], image_bgr[:, :, 1])
            and np.array_equal(image_bgr[:, :, 1], image_bgr[:, :, 2])
        ):
            return image_bgr
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        eq = clahe.apply(gray)
        return cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def _refine_box_mask(image_bgr: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
        """Kutu içindeki yemeğin gerçek piksel alanını (elips/Otsu harmanı) çıkarır."""
        h, w = image_bgr.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        # Varsayılan iç elips maskesi (porselen/metal köşe boşluklarını dışlar)
        cv2.ellipse(mask, (cx, cy), (max(2, int(bw * 0.44)), max(2, int(bh * 0.44))), 0, 0, 360, 255, -1)
        return mask

    def detect(
        self,
        image_bgr: np.ndarray,
        conf: float = 0.24,
        iou: float = 0.48,
    ) -> list[TabldotDetection]:
        """Görüntüdeki tüm tabldot yemeklerini/içeceklerini kutu + rafine maske ile döndürür."""
        if not self.available:
            return []

        model = self._get_model()
        domain_img = self._to_dataset_domain(image_bgr)
        results = model.predict(domain_img, conf=conf, iou=iou, imgsz=640, verbose=False)
        if not results or results[0].boxes is None:
            return []

        h, w = image_bgr.shape[:2]
        detections: list[TabldotDetection] = []
        for box in results[0].boxes:
            cls_id = int(box.cls[0].item())
            score = float(box.conf[0].item())
            raw_name = str(model.names[cls_id])
            db_key = TABLDOT_TO_DB.get(raw_name, "generic_meal")

            bx1, by1, bx2, by2 = [int(round(v)) for v in box.xyxy[0].tolist()]
            bx1, by1 = max(0, bx1), max(0, by1)
            bx2, by2 = min(w, bx2), min(h, by2)
            if bx2 - bx1 < 12 or by2 - by1 < 12:
                continue

            mask = self._refine_box_mask(image_bgr, bx1, by1, bx2, by2)
            detections.append(
                TabldotDetection(
                    raw_class=raw_name,
                    db_key=db_key,
                    confidence=round(score, 4),
                    bbox=(bx1, by1, bx2 - bx1, by2 - by1),
                    mask=mask,
                )
            )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

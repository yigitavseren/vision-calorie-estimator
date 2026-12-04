"""Fiziksel hacim-yoğunluk tabanlı kalori ve makro besin tahmin modülü.

Sabit porsiyon tablosu döndürmek yerine:
1. Kalibre edilmiş gerçek alan (cm^2)
2. Yemek kategorisinin tipik yüksekliği (h_cm) ve şekil doluluk katsayısı (k_shape)
3. Özkütle (g/cm^3)
4. 100 gram başına enerji ve makro besin değerleri
kullanılarak gramaj, kalori ve bilimsel belirsizlik aralığı (±%) hesaplanır.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass
class CalorieEstimate:
    """Kalori, gramaj, makro besin ve matematiksel formül dökümü."""

    food_key: str
    display_name_tr: str
    category: str
    area_cm2: float
    estimated_volume_cm3: float
    estimated_grams: float
    estimated_kcal: int
    kcal_min: int
    kcal_max: int
    uncertainty_pct: int
    protein_g: float
    carbs_g: float
    fat_g: float
    clamped: bool
    formula_breakdown: dict


class CalorieEstimator:
    """Alan ve özkütle modeline göre kalori tahmini yapar."""

    def __init__(self, nutrition_db_path: str | Path) -> None:
        with open(nutrition_db_path, "r", encoding="utf-8") as f:
            self.db: dict[str, dict] = json.load(f)

    def list_foods(self) -> list[dict]:
        """Arayüz için mevcut yemek listesini ve besin/fizik parametrelerini döndürür."""
        return [
            {
                "key": k,
                "name": v["display_name_tr"],
                "category": v.get("category", "general"),
                "kcal_per_100g": v["kcal_per_100g"],
                "protein_per_100g": v["protein_per_100g"],
                "carbs_per_100g": v["carbs_per_100g"],
                "fat_per_100g": v["fat_per_100g"],
                "density_g_per_cm3": v["density_g_per_cm3"],
                "typical_thickness_cm": v["typical_thickness_cm"],
                "standard_portion_g": v["standard_portion_g"],
            }
            for k, v in sorted(self.db.items(), key=lambda x: x[1]["display_name_tr"])
        ]

    def estimate(
        self,
        food_key: str,
        area_cm2: float,
        plate_detected: bool,
        classification_confidence: float,
        portion_multiplier: float = 1.0,
    ) -> CalorieEstimate:
        """Segmentasyon alanından hacim -> kütle -> kalori hesabını yapar."""
        key = food_key if food_key in self.db else "generic_meal"
        info = self.db[key]

        thickness_cm = float(info["typical_thickness_cm"])
        shape_factor = float(info["shape_factor"])
        density = float(info["density_g_per_cm3"])
        std_portion_g = float(info["standard_portion_g"])

        # Hacim: V = A * h * k_shape
        effective_area = max(5.0, float(area_cm2)) * max(0.3, float(portion_multiplier))
        raw_volume_cm3 = effective_area * thickness_cm * shape_factor
        raw_grams = raw_volume_cm3 * density

        # Makul porsiyon sınırları (tabak sınırı yoksa veya bölme içi çekimde şişmeyi önle)
        if plate_detected:
            min_g = max(25.0, std_portion_g * 0.35)
            max_g = std_portion_g * 1.55
        else:
            min_g = max(25.0, std_portion_g * 0.55)
            max_g = std_portion_g * 1.35
        clamped = raw_grams < min_g or raw_grams > max_g
        estimated_grams = min(max_g, max(min_g, raw_grams))
        effective_volume_cm3 = estimated_grams / density

        factor_100g = estimated_grams / 100.0
        estimated_kcal = factor_100g * float(info["kcal_per_100g"])
        protein_g = factor_100g * float(info["protein_per_100g"])
        carbs_g = factor_100g * float(info["carbs_per_100g"])
        fat_g = factor_100g * float(info["fat_per_100g"])

        # Belirsizlik aralığı: 2D -> 3D derinlik tahmini doğası gereği ±%14 - ±%28 aralığındadır
        uncertainty_pct = 14
        if not plate_detected:
            uncertainty_pct += 8
        if classification_confidence < 0.55:
            uncertainty_pct += 6

        kcal_int = int(round(estimated_kcal))
        kcal_min = max(10, int(round(estimated_kcal * (1.0 - uncertainty_pct / 100.0))))
        kcal_max = int(round(estimated_kcal * (1.0 + uncertainty_pct / 100.0)))

        return CalorieEstimate(
            food_key=key,
            display_name_tr=info["display_name_tr"],
            category=info["category"],
            area_cm2=round(effective_area, 2),
            estimated_volume_cm3=round(effective_volume_cm3, 1),
            estimated_grams=round(estimated_grams, 1),
            estimated_kcal=kcal_int,
            kcal_min=kcal_min,
            kcal_max=kcal_max,
            uncertainty_pct=uncertainty_pct,
            protein_g=round(protein_g, 1),
            carbs_g=round(carbs_g, 1),
            fat_g=round(fat_g, 1),
            clamped=clamped,
            formula_breakdown={
                "area_cm2": round(effective_area, 2),
                "thickness_cm": thickness_cm,
                "shape_factor": shape_factor,
                "density_g_per_cm3": density,
                "kcal_per_100g": info["kcal_per_100g"],
                "raw_grams": round(raw_grams, 1),
                "standard_portion_g": std_portion_g,
            },
        )

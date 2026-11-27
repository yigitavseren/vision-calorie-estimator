"""Yemek tanıma (sınıflandırma) modülü - Tekli ve Çoklu Bölge (Karma Tabak) destekli.

Üç modda çalışır:
1. Özel eğitilmiş / fine-tuned model (`models/food_classifier.pth` mevcutsa).
2. SigLIP-2 Çoklu-İstem Görsel-Dil Modeli (`open_clip`):
   100+ Türk ve dünya yemeğini tekli tabakta veya karma yemekhane tepsisinde
   (toplu GPU çıkarımı ile her bölgeyi ayrı ayrı) tanır.
3. Çevrimdışı Yedek Mod (ConvNeXt-Tiny ImageNet-1K).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms


@dataclass
class PredictionCandidate:
    """Tek bir yemek sınıfı tahmini."""

    food_key: str
    display_name_tr: str
    confidence: float
    raw_label: str


@dataclass
class ClassificationResult:
    """Sınıflandırma modülü çıktısı."""

    top_prediction: PredictionCandidate
    top_k: list[PredictionCandidate]
    model_mode: str
    device: str


class FoodClassifier:
    """SigLIP-2 (Varsayılan) + Fine-Tuned ConvNeXt destekli yemek sınıflandırıcı."""

    SIGLIP_MODEL_NAME = "ViT-B-16-SigLIP2"
    SIGLIP_PRETRAINED = "webli"

    def __init__(
        self,
        nutrition_db_path: str | Path,
        checkpoint_path: str | Path | None = None,
    ) -> None:
        self.nutrition_db_path = Path(nutrition_db_path)
        with open(self.nutrition_db_path, "r", encoding="utf-8") as f:
            self.nutrition_db: dict[str, dict] = json.load(f)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.models_dir = self.nutrition_db_path.parent.parent / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self.custom_classes: list[str] | None = None
        self.clip_model = None
        self.clip_preprocess = None
        self.clip_keys: list[str] = []
        self.clip_text_features: torch.Tensor | None = None
        self.adapter_indices: list[int] = []
        self.adapter_clip_idx: list[int] = []
        self.adapter_weights: torch.Tensor | None = None
        self.fallback_model: nn.Module | None = None
        self.fallback_categories: list[str] = []

        self.cls_transform = transforms.Compose(
            [
                transforms.Resize((236, 236)),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

        self.model_mode = self._init_backend()

    def _init_backend(self) -> str:
        if self.checkpoint_path and self.checkpoint_path.exists():
            ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
            classes = ckpt["classes"]
            arch = ckpt.get("arch", "convnext_tiny")
            if arch == "efficientnet_b0":
                model = models.efficientnet_b0(weights=None)
                model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
            else:
                model = models.convnext_tiny(weights=None)
                model.classifier[2] = nn.Linear(model.classifier[2].in_features, len(classes))
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(self.device).eval()
            self.fallback_model = model
            self.custom_classes = classes
            return f"fine_tuned_{arch} ({len(classes)} sınıf)"

        try:
            import open_clip

            model, _, preprocess = open_clip.create_model_and_transforms(
                self.SIGLIP_MODEL_NAME,
                pretrained=self.SIGLIP_PRETRAINED,
                device=self.device,
            )
            model.eval()
            tokenizer = open_clip.get_tokenizer(self.SIGLIP_MODEL_NAME)
            self.clip_model = model
            self.clip_preprocess = preprocess
            self._build_or_load_text_features(tokenizer)
            self._load_menu_adapter()
            if self.adapter_weights is not None:
                return f"SigLIP-2 + Menü Adaptörü ({len(self.clip_keys)} yemek, {len(self.adapter_clip_idx)} eğitilmiş)"
            return f"SigLIP-2 ({len(self.clip_keys)} yemek sınıfı)"
        except Exception as exc:
            print(f"[Uyarı] SigLIP-2 yüklenemedi ({exc}), ConvNeXt-Tiny yedeğine geçiliyor.")

        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        self.fallback_categories = list(weights.meta["categories"])
        model = models.convnext_tiny(weights=weights).to(self.device).eval()
        self.fallback_model = model
        return "imagenet1k_convnext_fallback"

    def _build_or_load_text_features(self, tokenizer) -> None:
        cache_file = self.models_dir / "siglip2_food_text_cache.pt"
        db_mtime = self.nutrition_db_path.stat().st_mtime
        cache_version = 2

        if cache_file.exists():
            try:
                cached = torch.load(cache_file, map_location=self.device, weights_only=False)
                if (
                    cached.get("model_name") == self.SIGLIP_MODEL_NAME
                    and cached.get("cache_version") == cache_version
                    and abs(cached.get("db_mtime", 0.0) - db_mtime) < 1.0
                ):
                    self.clip_keys = cached["keys"]
                    self.clip_text_features = cached["features"].to(self.device)
                    return
            except Exception:
                pass

        keys: list[str] = []
        class_embeddings: list[torch.Tensor] = []

        with torch.inference_mode():
            for key, info in self.nutrition_db.items():
                if key == "generic_meal":
                    continue
                prompts = info.get("clip_prompts") or [info["display_name_tr"]]
                expanded = []
                for p in prompts:
                    expanded.append(p)
                    expanded.append(f"photo of {p}")
                    expanded.append(f"Turkish or restaurant dish: {p}")

                tokens = tokenizer(expanded).to(self.device)
                feats = self.clip_model.encode_text(tokens)
                feats = F.normalize(feats, dim=-1)
                mean_feat = F.normalize(feats.mean(dim=0, keepdim=True), dim=-1)
                keys.append(key)
                class_embeddings.append(mean_feat.squeeze(0))

        self.clip_keys = keys
        self.clip_text_features = torch.stack(class_embeddings, dim=0).to(self.device)
        torch.save(
            {
                "model_name": self.SIGLIP_MODEL_NAME,
                "cache_version": cache_version,
                "db_mtime": db_mtime,
                "keys": self.clip_keys,
                "features": self.clip_text_features.cpu(),
            },
            cache_file,
        )

    def _load_menu_adapter(self) -> None:
        """Varsa Ekim menüsü görselleriyle eğitilmiş görsel prototip adaptörünü yükler."""
        adapter_file = self.models_dir / "siglip2_menu_adapter.pt"
        if not adapter_file.exists():
            return
        try:
            ckpt = torch.load(adapter_file, map_location=self.device, weights_only=False)
            if ckpt.get("model_name") != self.SIGLIP_MODEL_NAME:
                return
            classes = ckpt["classes"]
            weights = ckpt["weights"].to(self.device)
            ad_idx, cl_idx = [], []
            for i, cname in enumerate(classes):
                if cname in self.clip_keys:
                    ad_idx.append(i)
                    cl_idx.append(self.clip_keys.index(cname))
            if cl_idx:
                self.adapter_indices = ad_idx
                self.adapter_clip_idx = cl_idx
                self.adapter_weights = weights[ad_idx]
        except Exception:
            self.adapter_weights = None

    def _compute_fused_logits(self, img_feat: torch.Tensor) -> tuple[np.ndarray, torch.Tensor]:
        """Metin ve görsel adaptör benzerliklerini ölçek-uyumlu (bounded residual) olarak birleştirir."""
        sims = (img_feat @ self.clip_text_features.T).cpu().numpy()
        logit_scale = float(self.clip_model.logit_scale.exp().item())
        logits = torch.from_numpy(sims * logit_scale).float()

        if self.adapter_weights is not None and self.adapter_clip_idx:
            vis_sims = (img_feat @ self.adapter_weights.T).float()
            vis_probs = torch.softmax(vis_sims * 22.0, dim=-1)
            # Modality-gap şişmesini önlemek için yalnızca sınırlı (+2.8) olasılık desteği ekle
            for j, cidx in enumerate(self.adapter_clip_idx):
                logits[cidx] = logits[cidx] + 2.8 * vis_probs[j]

        return sims, logits

    def _apply_cv_feature_priors(
        self,
        logits: torch.Tensor,
        image_bgr: np.ndarray,
        food_mask: np.ndarray | None,
    ) -> torch.Tensor:
        """Görsel olarak çok yakın çiftleri (Cacık/Yayla, Mercimek/Ezogelin) klasik CV öznitelikleriyle ayırır."""
        if not self.clip_keys:
            return logits

        roi = image_bgr
        mask = food_mask
        if mask is None or np.sum(mask > 0) < 200:
            h, w = roi.shape[:2]
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.rectangle(mask, (int(w * 0.15), int(h * 0.15)), (int(w * 0.85), int(h * 0.85)), 255, -1)

        # Kase/bölme kenarını dışlamak için iç bölgeyi hafifçe aşındır
        inner = cv2.erode(mask, np.ones((11, 11), np.uint8))
        if np.sum(inner > 0) < 150:
            inner = mask
        inner_bool = inner > 0

        # 1) Yeşil salatalık oranı (HSV): Cacık vs Yayla Çorbası ayrımı
        if "cacik" in self.clip_keys and "yayla_corbasi" in self.clip_keys:
            c_idx = self.clip_keys.index("cacik")
            y_idx = self.clip_keys.index("yayla_corbasi")
            # Yalnızca ikisi de üst adaylardaysa devreye gir
            if max(float(logits[c_idx]), float(logits[y_idx])) >= float(logits.max()) - 3.5:
                hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                green_px = (hsv[:, :, 0] >= 32) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] >= 36) & (hsv[:, :, 2] >= 40)
                green_ratio = float(np.sum(green_px & inner_bool)) / max(1, int(np.sum(inner_bool)))
                if green_ratio >= 0.045:
                    logits[c_idx] = logits[c_idx] + 1.8
                    logits[y_idx] = logits[y_idx] - 0.8
                elif green_ratio < 0.020:
                    logits[y_idx] = logits[y_idx] + 1.3
                    logits[c_idx] = logits[c_idx] - 0.5

        # 2) İç doku yoğunluğu + LAB kırmızılığı: Sarı pürüzsüz Mercimek vs Kırmızı taneli Ezogelin ayrımı
        if "mercimek_corbasi" in self.clip_keys and "ezogelin_corbasi" in self.clip_keys:
            m_idx = self.clip_keys.index("mercimek_corbasi")
            e_idx = self.clip_keys.index("ezogelin_corbasi")
            if max(float(logits[m_idx]), float(logits[e_idx])) >= float(logits.max()) - 4.0:
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                lab_a = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)[:, :, 1]
                mean_a = float(np.mean(lab_a[inner_bool]))  # >128 kırmızıya kayar (OpenCV LAB a* orta=128)
                lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
                lap_mean = float(np.mean(lap[inner_bool]))
                if lap_mean >= 15.0 and mean_a >= 143.0:
                    logits[e_idx] = logits[e_idx] + 2.6
                elif lap_mean < 14.0 or mean_a < 138.0:
                    logits[m_idx] = logits[m_idx] + 1.8
                    logits[e_idx] = logits[e_idx] - 0.8

        return logits

    def _resolve_db_key(self, raw_class: str) -> str:
        norm = raw_class.strip().lower().replace(" ", "_")
        if norm in self.nutrition_db:
            return norm
        return "generic_meal"

    def _crop_mask_roi(
        self,
        image_bgr: np.ndarray,
        mask: np.ndarray | None,
        fade_outside: bool = False,
        pad_ratio: float = 0.16,
    ) -> Image.Image:
        """Maske sınırına göre kırpar; karma tabakta dış komşu yemekleri yumuşakça maskeler."""
        if mask is not None and np.sum(mask > 0) > 250:
            ys, xs = np.where(mask > 0)
            h, w = image_bgr.shape[:2]
            box_w = int(xs.max() - xs.min())
            box_h = int(ys.max() - ys.min())
            pad_x = max(14, int(box_w * pad_ratio))
            pad_y = max(14, int(box_h * pad_ratio))
            x1 = max(0, int(xs.min()) - pad_x)
            y1 = max(0, int(ys.min()) - pad_y)
            x2 = min(w, int(xs.max()) + pad_x)
            y2 = min(h, int(ys.max()) + pad_y)

            crop = image_bgr[y1:y2, x1:x2].copy()
            if fade_outside:
                sub_mask = mask[y1:y2, x1:x2] > 0
                bg_fill = np.full_like(crop, 128)
                blended = cv2.addWeighted(crop, 0.15, bg_fill, 0.85, 0)
                crop[~sub_mask] = blended[~sub_mask]
        else:
            crop = image_bgr
        return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

    def _candidates_from_probs(
        self,
        probs: np.ndarray,
        sims: np.ndarray | None,
        top_k: int,
    ) -> list[PredictionCandidate]:
        top_indices = np.argsort(probs)[::-1][:top_k]
        out: list[PredictionCandidate] = []
        for idx in top_indices:
            key = self.clip_keys[int(idx)]
            info = self.nutrition_db[key]
            raw_lbl = f"sim={float(sims[int(idx)]):.3f}" if sims is not None else key
            out.append(
                PredictionCandidate(
                    food_key=key,
                    display_name_tr=info["display_name_tr"],
                    confidence=round(float(probs[int(idx)]), 4),
                    raw_label=raw_lbl,
                )
            )
        return out

    @torch.inference_mode()
    def predict(
        self,
        image_bgr: np.ndarray,
        food_mask: np.ndarray | None = None,
        plate_mask: np.ndarray | None = None,
        yolo_detections: list[dict] | None = None,
        top_k: int = 3,
    ) -> ClassificationResult:
        """Tam kare + tabak ROI + yemek ROI görünümlerini birleştirerek tek tabak sınıflandırır."""
        pil_full = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        pil_plate = self._crop_mask_roi(image_bgr, plate_mask, fade_outside=False)
        pil_food = self._crop_mask_roi(image_bgr, food_mask, fade_outside=False)

        if self.clip_model is not None and self.clip_text_features is not None:
            img_tensors = torch.stack(
                [
                    self.clip_preprocess(pil_full),
                    self.clip_preprocess(pil_plate),
                    self.clip_preprocess(pil_food),
                ]
            ).to(self.device)

            img_feats = F.normalize(self.clip_model.encode_image(img_tensors), dim=-1)
            combined_feat = F.normalize(
                0.50 * img_feats[0] + 0.30 * img_feats[1] + 0.20 * img_feats[2],
                dim=-1,
            )

            sims, logits = self._compute_fused_logits(combined_feat)
            logits = self._apply_cv_feature_priors(logits, image_bgr, food_mask)

            if yolo_detections:
                for det in yolo_detections:
                    dk = det["db_key"]
                    if dk in self.clip_keys:
                        idx = self.clip_keys.index(dk)
                        logits[idx] = logits[idx] + float(det["confidence"]) * 3.5

            probs = torch.softmax(logits, dim=-1).numpy()
            candidates = self._candidates_from_probs(probs, sims, top_k=top_k)
            return ClassificationResult(
                top_prediction=candidates[0],
                top_k=candidates,
                model_mode=self.model_mode,
                device=str(self.device),
            )

        assert self.fallback_model is not None
        batch = torch.stack([self.cls_transform(pil_full), self.cls_transform(pil_food)]).to(self.device)
        logits = self.fallback_model(batch)
        probs = torch.softmax(logits, dim=1)
        avg_probs = (0.55 * probs[0] + 0.45 * probs[1]).cpu().numpy()
        return self._fallback_result(avg_probs, top_k)

    @torch.inference_mode()
    def predict_regions_batch(
        self,
        image_bgr: np.ndarray,
        region_masks: list[np.ndarray],
        top_k: int = 3,
    ) -> list[ClassificationResult]:
        """Karma tabak / tabldot içindeki tüm yemek bölgelerini tek GPU batch'inde sınıflandırır."""
        if not region_masks:
            return []

        if self.clip_model is not None and self.clip_text_features is not None:
            tensors = []
            for rmask in region_masks:
                pil_masked = self._crop_mask_roi(image_bgr, rmask, fade_outside=True, pad_ratio=0.10)
                pil_tight = self._crop_mask_roi(image_bgr, rmask, fade_outside=False, pad_ratio=0.06)
                tensors.append(self.clip_preprocess(pil_masked))
                tensors.append(self.clip_preprocess(pil_tight))

            batch_t = torch.stack(tensors).to(self.device)
            feats = F.normalize(self.clip_model.encode_image(batch_t), dim=-1)
            logit_scale = float(self.clip_model.logit_scale.exp().item())

            results: list[ClassificationResult] = []
            for i in range(len(region_masks)):
                f_masked = feats[2 * i]
                f_tight = feats[2 * i + 1]
                # Komşu yemek sızıntısını engellemek için maskelenmiş kırpmaya %75 ağırlık ver
                comb = F.normalize(0.75 * f_masked + 0.25 * f_tight, dim=-1)
                sims, logits = self._compute_fused_logits(comb)
                probs = torch.softmax(logits, dim=-1).numpy()
                candidates = self._candidates_from_probs(probs, sims, top_k=top_k)
                results.append(
                    ClassificationResult(
                        top_prediction=candidates[0],
                        top_k=candidates,
                        model_mode=self.model_mode,
                        device=str(self.device),
                    )
                )
            return results

        # Yedek modelde her bölgeyi ayrı çalıştır
        return [
            self.predict(image_bgr, food_mask=rmask, plate_mask=rmask, top_k=top_k)
            for rmask in region_masks
        ]

    def _fallback_result(self, avg_probs: np.ndarray, top_k: int) -> ClassificationResult:
        candidates = []
        if self.custom_classes is not None:
            for idx in np.argsort(avg_probs)[::-1][:top_k]:
                raw_lbl = self.custom_classes[int(idx)]
                db_key = self._resolve_db_key(raw_lbl)
                candidates.append(
                    PredictionCandidate(
                        food_key=db_key,
                        display_name_tr=self.nutrition_db[db_key]["display_name_tr"],
                        confidence=round(float(avg_probs[int(idx)]), 4),
                        raw_label=raw_lbl,
                    )
                )
        else:
            top_idx = int(np.argmax(avg_probs))
            candidates.append(
                PredictionCandidate(
                    food_key="generic_meal",
                    display_name_tr=self.nutrition_db["generic_meal"]["display_name_tr"],
                    confidence=round(float(avg_probs[top_idx]), 4),
                    raw_label=self.fallback_categories[top_idx],
                )
            )
        return ClassificationResult(
            top_prediction=candidates[0],
            top_k=candidates,
            model_mode=self.model_mode,
            device=str(self.device),
        )

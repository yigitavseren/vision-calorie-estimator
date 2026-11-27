"""Ekim 2026 Yemekhane Menüsü için Hibrit Veri Toplama ve SigLIP-2 Görsel Adaptör Eğitimi.

Adımlar:
1. Yerel `data/tabldot_dataset` içindeki gerçek yemekhane kutularından menü sınıflarına ait kırpımları çıkarır.
2. Eksik kalan menü sınıfları için Wikimedia Commons `generator=search` tekli API çağrısı
   ve 429 bekleme (backoff) ile gerçek örnek fotoğraflar indirir.
3. RTX 4060 GPU üzerinde ViT-B-16-SigLIP2 görsel özniteliklerini çıkarır ve
   `models/siglip2_menu_adapter.pt` + `models/menu_adapter_curves.png` dosyalarını üretir.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import urllib.parse
import urllib.request

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.pipeline.tabldot_detector import TABLDOT_TO_DB

MENU_QUERIES: dict[str, str] = {
    "domates_corbasi": "Tomato soup bowl",
    "mercimek_corbasi": "Mercimek corbasi",
    "tavuk_suyu_corbasi": "Chicken noodle soup",
    "yayla_corbasi": "Yayla corbasi",
    "mantar_corbasi": "Cream of mushroom soup",
    "dugun_corbasi": "Dugun corbasi",
    "ezogelin_corbasi": "Ezogelin corbasi",
    "sebze_corbasi": "Vegetable soup bowl",
    "havuc_corbasi": "Carrot soup bowl",
    "tavuk_schnitzel": "Chicken schnitzel",
    "kiymali_patates": "Patates oturtma",
    "kuru_fasulye": "Kuru fasulye",
    "rosto_kofte": "Meatloaf slices gravy",
    "doner_kebap": "Doner kebab plate",
    "tavuk_doner": "Chicken shawarma plate",
    "bezelye_yemegi": "Green peas stew",
    "citir_tavuk": "Crispy chicken tenders",
    "tavuk_sote": "Tavuk sote",
    "nohut_yemegi": "Nohut yemegi chickpea",
    "kofte": "Izgara kofte",
    "patlican_musakka": "Patlican musakka",
    "kadinbudu_kofte": "Kadinbudu kofte",
    "izmir_kofte": "Izmir kofte",
    "firin_tavuk_patates": "Roasted chicken potatoes",
    "karisik_kizartma": "Karisik kizartma",
    "arnavut_cigeri": "Arnavut cigeri",
    "tavuk_kavurma": "Chicken saute",
    "sebzeli_kofte": "Meatballs vegetables",
    "turlu": "Turlu vegetable stew",
    "sade_makarna": "Penne pasta plate",
    "pirinc_pilavi": "Turkish rice pilaf",
    "bulgur_pilavi": "Bulgur pilaf",
    "sehriye_pilavi": "Orzo pilaf",
    "nohutlu_pilav": "Nohutlu pilav",
    "ayran": "Turkish ayran",
    "elma": "Fresh red apple",
    "muz": "Yellow banana fruit",
    "mandalina": "Tangerine mandarin fruit",
    "portakal": "Orange citrus fruit",
    "armut": "Pear fruit",
    "cacik": "Cacik bowl",
    "yogurt": "Plain yogurt bowl",
    "coban_salata": "Coban salatasi",
    "tursu": "Pickled vegetables tursu",
}


def harvest_from_tabldot_dataset(out_dir: Path, max_per_class: int = 12) -> None:
    """Yerel tabldot veri setindeki etiketli yemek kutularından kırpımlar toplar."""
    ds_dir = ROOT / "data" / "tabldot_dataset"
    dy_path = ds_dir / "data.yaml"
    if not dy_path.exists():
        return

    names = yaml.safe_load(dy_path.read_text(encoding="utf-8"))["names"]
    counts: dict[str, int] = {}

    for split in ("train", "valid"):
        lbl_dir = ds_dir / split / "labels"
        img_dir = ds_dir / split / "images"
        if not lbl_dir.exists():
            continue
        for lp in sorted(lbl_dir.glob("*.txt")):
            img_matches = list(img_dir.glob(lp.stem + ".*"))
            if not img_matches:
                continue
            img = cv2.imread(str(img_matches[0]))
            if img is None:
                continue
            ih, iw = img.shape[:2]
            for line in lp.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                raw_cls = names[int(parts[0])]
                db_key = TABLDOT_TO_DB.get(raw_cls)
                if not db_key or db_key not in MENU_QUERIES:
                    continue
                cls_dir = out_dir / db_key
                cls_dir.mkdir(parents=True, exist_ok=True)
                cur = counts.get(db_key, len(list(cls_dir.glob("*.jpg"))))
                if cur >= max_per_class:
                    continue
                cx, cy, bw, bh = [float(v) for v in parts[1:5]]
                x1 = max(0, int((cx - bw / 2.0) * iw))
                y1 = max(0, int((cy - bh / 2.0) * ih))
                x2 = min(iw, int((cx + bw / 2.0) * iw))
                y2 = min(ih, int((cy + bh / 2.0) * ih))
                if x2 - x1 < 70 or y2 - y1 < 70:
                    continue
                crop = img[y1:y2, x1:x2]
                cv2.imwrite(str(cls_dir / f"td_{cur:02d}.jpg"), crop)
                counts[db_key] = cur + 1

    print("Yerel tabldot kırpımlarından toplanan sınıflar:", len(counts))


def _urlopen_retry(url: str, headers: dict, retries: int = 3) -> bytes:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=15) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < retries - 1:
                wait = 4.0 * (attempt + 1)
                time.sleep(wait)
                continue
            raise


def collect_menu_images(out_dir: Path, max_per_class: int = 5) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    harvest_from_tabldot_dataset(out_dir, max_per_class=max(max_per_class, 10))
    headers = {"User-Agent": "VisionCalorieMenuTrainer/1.0 (https://github.com/yigitavseren/vision-calorie-estimator)"}

    for food_key, query in MENU_QUERIES.items():
        cls_dir = out_dir / food_key
        cls_dir.mkdir(parents=True, exist_ok=True)
        existing = list(cls_dir.glob("*.jpg"))
        if len(existing) >= max_per_class:
            continue

        downloaded = len(existing)
        time.sleep(1.2)
        api = (
            "https://commons.wikimedia.org/w/api.php?action=query&generator=search"
            "&gsrsearch=" + urllib.parse.quote(query)
            + "&gsrnamespace=6&gsrlimit=8&prop=imageinfo&iiprop=url&iiurlwidth=512&format=json"
        )
        try:
            raw = _urlopen_retry(api, headers)
            pages = list(json.loads(raw.decode()).get("query", {}).get("pages", {}).values())
        except Exception as exc:
            print(f"  [Uyari] {food_key}: {exc}")
            continue

        for pg in pages:
            if downloaded >= max_per_class:
                break
            info = pg.get("imageinfo", [{}])[0]
            url = info.get("thumburl") or info.get("url")
            if not url or not url.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            time.sleep(0.5)
            try:
                img_bytes = _urlopen_retry(url, headers, retries=2)
                img = cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is None or min(img.shape[:2]) < 110:
                    continue
                cv2.imwrite(str(cls_dir / f"wm_{downloaded:02d}.jpg"), img)
                downloaded += 1
            except Exception:
                continue
        print(f"  {food_key:22s}: {downloaded} görsel hazır")


def augment_views(img_bgr: np.ndarray) -> list[Image.Image]:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    views = [Image.fromarray(rgb), Image.fromarray(cv2.flip(rgb, 1))]
    crop = rgb[int(h * 0.08):int(h * 0.92), int(w * 0.08):int(w * 0.92)]
    views.append(Image.fromarray(crop))
    bright = np.clip(rgb.astype(np.float32) * 1.12, 0, 255).astype(np.uint8)
    views.append(Image.fromarray(bright))
    return views


@torch.inference_mode()
def extract_features(data_dir: Path, model, preprocess, device: torch.device):
    train_x, train_y = [], []
    val_x, val_y = [], []
    classes = sorted([d.name for d in data_dir.iterdir() if d.is_dir() and len(list(d.glob("*.jpg"))) >= 2])

    for cls_idx, cls_name in enumerate(classes):
        imgs = sorted((data_dir / cls_name).glob("*.jpg"))
        # En az 1 örneği doğrulamaya, kalanını eğitime ayır (mümkünse renkli görseller öncelikli)
        n_val = max(1, int(round(len(imgs) * 0.25)))
        val_imgs = imgs[:n_val]
        tr_imgs = imgs[n_val:]

        for p in tr_imgs:
            im = cv2.imread(str(p))
            if im is None:
                continue
            views = augment_views(im)
            t = torch.stack([preprocess(v) for v in views]).to(device)
            feats = F.normalize(model.encode_image(t), dim=-1).cpu()
            for f in feats:
                train_x.append(f)
                train_y.append(cls_idx)

        for p in val_imgs:
            im = cv2.imread(str(p))
            if im is None:
                continue
            pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            t = preprocess(pil).unsqueeze(0).to(device)
            feat = F.normalize(model.encode_image(t), dim=-1).squeeze(0).cpu()
            val_x.append(feat)
            val_y.append(cls_idx)

    return (
        torch.stack(train_x),
        torch.tensor(train_y, dtype=torch.long),
        torch.stack(val_x),
        torch.tensor(val_y, dtype=torch.long),
        classes,
    )


def train_adapter(args) -> None:
    import open_clip

    data_dir = ROOT / "data" / "menu_foods"
    if not args.skip_download:
        print("1) Menü yemekleri için gerçek fotoğraflar toplanıyor...")
        collect_menu_images(data_dir, max_per_class=args.max_per_class)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"2) SigLIP-2 görsel öznitelikleri çıkarılıyor ({device})...")
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-16-SigLIP2", pretrained="webli", device=device)
    model.eval()

    tr_x, tr_y, va_x, va_y, classes = extract_features(data_dir, model, preprocess, device)
    print(f"Eğitilen sınıf sayısı: {len(classes)} | Eğitim vektörü: {len(tr_x)} | Doğrulama vektörü: {len(va_x)}")

    dim = tr_x.shape[1]
    prototypes = torch.zeros(len(classes), dim)
    for c in range(len(classes)):
        mask = tr_y == c
        prototypes[c] = F.normalize(tr_x[mask].mean(dim=0, keepdim=True), dim=-1).squeeze(0)

    head = nn.Linear(dim, len(classes), bias=False).to(device)
    with torch.no_grad():
        head.weight.copy_(prototypes.to(device))

    tr_x, tr_y = tr_x.to(device), tr_y.to(device)
    va_x, va_y = va_x.to(device), va_y.to(device)

    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=2e-2)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scale = 26.0

    best_val_acc = 0.0
    best_weights = prototypes.clone()
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, args.epochs + 1):
        head.train()
        optimizer.zero_grad()
        w_norm = F.normalize(head.weight, dim=-1)
        logits = (tr_x @ w_norm.T) * scale
        loss = criterion(logits, tr_y)
        loss.backward()
        optimizer.step()

        tr_acc = float((logits.argmax(dim=1) == tr_y).float().mean().item())

        head.eval()
        with torch.inference_mode():
            w_norm = F.normalize(head.weight, dim=-1)
            v_logits = (va_x @ w_norm.T) * scale
            v_loss = float(criterion(v_logits, va_y).item())
            v_acc = float((v_logits.argmax(dim=1) == va_y).float().mean().item())

        history["train_loss"].append(float(loss.item()))
        history["val_loss"].append(v_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(v_acc)

        if v_acc >= best_val_acc:
            best_val_acc = v_acc
            best_weights = F.normalize(head.weight.detach(), dim=-1).cpu()

        if epoch % 10 == 0 or epoch == 1 or epoch == args.epochs:
            print(f"[Epoch {epoch:02d}/{args.epochs:02d}] Train Acc: {tr_acc:.3f} | Val Acc: {v_acc:.3f} | Val Loss: {v_loss:.4f}")

    out_pt = ROOT / "models" / "siglip2_menu_adapter.pt"
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": "ViT-B-16-SigLIP2",
            "classes": classes,
            "weights": best_weights,
            "val_acc": best_val_acc,
        },
        out_pt,
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ep_range = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(ep_range, history["train_loss"], label="Train Loss")
    axes[0].plot(ep_range, history["val_loss"], label="Val Loss")
    axes[0].set_title("Menu Adaptör Kaybı")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(ep_range, history["train_acc"], label="Train Acc")
    axes[1].plot(ep_range, history["val_acc"], label="Val Acc")
    axes[1].set_title("Menu Adaptör Doğruluğu")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(ROOT / "models" / "menu_adapter_curves.png", dpi=150)
    plt.close(fig)
    print(f"Menu adaptörü kaydedildi -> {out_pt} (En iyi Val Acc: {best_val_acc:.3f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ekim 2026 Menü Adaptörü Toplayıcı & Eğitim")
    parser.add_argument("--max-per-class", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--skip-download", action="store_true")
    train_adapter(parser.parse_args())

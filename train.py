"""RTX 4060 GPU için Yemek Sınıflandırıcı Eğitim / Fine-Tuning Scripti.

Kullanım örnekleri:
1) Özel Türk mutfağı veri seti (data/custom_foods/<sinif_adi>/*.jpg):
   python train.py --dataset custom --data-dir data/custom_foods --epochs 15

2) Food-101 veri seti (otomatik indirir ve tüm/seçili sınıflarla eğitir):
   python train.py --dataset food101 --epochs 10 --batch-size 32
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, models, transforms


def build_transforms():
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.72, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.22, contrast=0.22, saturation=0.2, hue=0.04),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((236, 236)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_tf, val_tf


def load_datasets(args):
    train_tf, val_tf = build_transforms()
    if args.dataset == "food101":
        root = Path(args.data_dir or "data/food101")
        train_ds = datasets.Food101(root=str(root), split="train", transform=train_tf, download=True)
        val_ds = datasets.Food101(root=str(root), split="test", transform=val_tf, download=True)
        classes = train_ds.classes
        if args.max_samples_per_class > 0:
            # Hızlı deneyler için sınıf başına örnek sınırı
            def _limit(ds):
                counts = {}
                indices = []
                for idx, label in enumerate(ds._labels):
                    c = counts.get(label, 0)
                    if c < args.max_samples_per_class:
                        indices.append(idx)
                        counts[label] = c + 1
                return Subset(ds, indices)

            train_ds = _limit(train_ds)
            val_ds = _limit(val_ds)
        return train_ds, val_ds, classes

    # Custom ImageFolder
    data_root = Path(args.data_dir)
    if (data_root / "train").exists() and (data_root / "val").exists():
        train_ds = datasets.ImageFolder(str(data_root / "train"), transform=train_tf)
        val_ds = datasets.ImageFolder(str(data_root / "val"), transform=val_tf)
        return train_ds, val_ds, train_ds.classes

    full_train = datasets.ImageFolder(str(data_root), transform=train_tf)
    full_val = datasets.ImageFolder(str(data_root), transform=val_tf)
    n_total = len(full_train)
    n_val = max(1, int(0.2 * n_total))
    n_train = n_total - n_val
    gen = torch.Generator().manual_seed(42)
    train_sub, val_sub = random_split(range(n_total), [n_train, n_val], generator=gen)
    return Subset(full_train, train_sub.indices), Subset(full_val, val_sub.indices), full_train.classes


def create_model(arch: str, num_classes: int) -> nn.Module:
    if arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model

    model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
    return model


def save_training_curves(history: dict, out_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, history["train_loss"], label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], label="Val Loss")
    axes[0].set_title("Eğitim & Doğrulama Kaybı (Loss)")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="Train Acc")
    axes[1].plot(epochs, history["val_acc"], label="Val Acc")
    axes[1].set_title("Eğitim & Doğrulama Doğruluğu (Accuracy)")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device} | Mimari: {args.arch}")

    train_ds, val_ds, classes = load_datasets(args)
    print(f"Sınıf sayısı: {len(classes)} | Eğitim: {len(train_ds)} | Doğrulama: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = create_model(args.arch, len(classes)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_val_acc = 0.0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    out_ckpt = Path(args.output)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(imgs)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            tr_loss += loss.item() * imgs.size(0)
            tr_correct += (logits.argmax(dim=1) == labels).sum().item()
            tr_total += imgs.size(0)

        scheduler.step()

        model.eval()
        va_loss, va_correct, va_total = 0.0, 0, 0
        with torch.inference_mode():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    logits = model(imgs)
                    loss = criterion(logits, labels)
                va_loss += loss.item() * imgs.size(0)
                va_correct += (logits.argmax(dim=1) == labels).sum().item()
                va_total += imgs.size(0)

        tr_loss_avg = tr_loss / max(1, tr_total)
        va_loss_avg = va_loss / max(1, va_total)
        tr_acc = tr_correct / max(1, tr_total)
        va_acc = va_correct / max(1, va_total)

        history["train_loss"].append(tr_loss_avg)
        history["val_loss"].append(va_loss_avg)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        print(
            f"[Epoch {epoch:02d}/{args.epochs:02d}] "
            f"Train Loss: {tr_loss_avg:.4f} Acc: {tr_acc:.3f} | "
            f"Val Loss: {va_loss_avg:.4f} Acc: {va_acc:.3f} | {time.time() - t0:.1f}s"
        )

        if va_acc >= best_val_acc:
            best_val_acc = va_acc
            torch.save(
                {
                    "arch": args.arch,
                    "classes": classes,
                    "val_acc": best_val_acc,
                    "model_state_dict": model.state_dict(),
                },
                out_ckpt,
            )

    save_training_curves(history, out_ckpt.parent / "training_curves.png")
    print(f"Eğitim tamamlandı! En iyi Val Acc: {best_val_acc:.4f} -> {out_ckpt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Yemek sınıflandırıcı GPU fine-tuning")
    parser.add_argument("--dataset", choices=["custom", "food101"], default="custom")
    parser.add_argument("--data-dir", default="data/custom_foods")
    parser.add_argument("--arch", choices=["convnext_tiny", "efficientnet_b0"], default="convnext_tiny")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-samples-per-class", type=int, default=0)
    parser.add_argument("--output", default="models/food_classifier.pth")
    train(parser.parse_args())

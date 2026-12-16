"""CPU-friendly PyTorch MobileNetV2 fine-tuning and evaluation for TB chest X-rays."""

from __future__ import annotations

import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from model_loader import DEFAULT_MEAN, DEFAULT_STD, build_eval_transform, build_mobilenet_v2

MODEL_DIR = Path(__file__).resolve().parent
DATA_DIR = MODEL_DIR / "data" / "processed"
MANIFEST_PATH = MODEL_DIR / "data" / "dataset_manifest.json"
WEIGHTS_PATH = MODEL_DIR / "tb_model.pth"
METRICS_PATH = MODEL_DIR / "metrics.json"
PLOT_PATH = MODEL_DIR / "evaluation_plots.png"
SAMPLES_DIR = MODEL_DIR / "samples"

SEED = 42
IMAGE_SIZE = 192
BATCH_SIZE = 16
HEAD_EPOCHS = 3
FINETUNE_EPOCHS = 20


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class ChestXRayDataset(Dataset):
    def __init__(self, samples: List[Tuple[Path, int]], transform: transforms.Compose) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        path, label = self.samples[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
        tensor = self.transform(rgb)
        return tensor, torch.tensor(float(label), dtype=torch.float32)


def collect_samples(data_dir: Path) -> List[Tuple[Path, int]]:
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Processed dataset directory not found: {data_dir}. "
            "Run `python model/download_dataset.py` first."
        )
    samples: List[Tuple[Path, int]] = []
    for label_idx, folder_name in [(0, "Normal"), (1, "TB")]:
        folder = data_dir / folder_name
        if not folder.exists():
            continue
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                samples.append((p, label_idx))
    if len(samples) < 20:
        raise RuntimeError(f"Expected >= 20 images in {data_dir}, found {len(samples)}.")
    return samples


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
) -> Dict[str, object]:
    model.eval()
    total_loss = 0.0
    all_probs: List[float] = []
    all_labels: List[int] = []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x).squeeze(1)
            loss = criterion(logits, y)
            total_loss += float(loss.item()) * x.size(0)
            probs = torch.sigmoid(logits).cpu().numpy().tolist()
            all_probs.extend(probs)
            all_labels.extend([int(v) for v in y.cpu().numpy().tolist()])

    y_true = np.array(all_labels, dtype=int)
    y_prob = np.array(all_probs, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auc = 0.5
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    return {
        "loss": total_loss / max(1, len(y_true)),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "auc": auc,
        "confusion_matrix": cm,
        "y_true": y_true,
        "y_prob": y_prob,
    }


def save_evaluation_plot(
    history: Dict[str, List[float]],
    test_res: Dict[str, object],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1. Confusion Matrix
    cm = np.array(test_res["confusion_matrix"])
    im = axes[0].imshow(cm, cmap="Blues")
    axes[0].set_title("Test Confusion Matrix")
    axes[0].set_xticks([0, 1], labels=["Normal", "TB"])
    axes[0].set_yticks([0, 1], labels=["Normal", "TB"])
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            axes[0].text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    # 2. ROC Curve
    y_true = test_res["y_true"]
    y_prob = test_res["y_prob"]
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    axes[1].plot(fpr, tpr, color="#0284c7", lw=2.2, label=f"AUC = {test_res['auc']:.3f}")
    axes[1].plot([0, 1], [0, 1], color="#94a3b8", lw=1.2, linestyle="--")
    axes[1].set_title("Test ROC Curve")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right")
    axes[1].grid(alpha=0.25)

    # 3. Training vs Validation Loss & Val AUC
    epochs = list(range(1, len(history["train_loss"]) + 1))
    axes[2].plot(epochs, history["train_loss"], label="Train Loss", color="#0f172a", lw=2)
    axes[2].plot(epochs, history["val_loss"], label="Val Loss", color="#ef4444", lw=2)
    axes[2].plot(epochs, history["val_auc"], label="Val AUC", color="#10b981", lw=2, linestyle="--")
    axes[2].set_title("Training History")
    axes[2].set_xlabel("Epoch")
    axes[2].legend(loc="best")
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def export_sample_test_images(test_samples: List[Tuple[Path, int]]) -> Dict[str, str]:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    exported = {}
    for label_val, name in [(0, "sample_normal.png"), (1, "sample_tb.png")]:
        matches = [p for p, lbl in test_samples if lbl == label_val]
        if matches:
            dst = SAMPLES_DIR / name
            shutil.copyfile(matches[0], dst)
            exported[name] = str(dst.relative_to(ROOT_DIR))
    return exported


def train() -> None:
    set_seed(SEED)
    torch.set_num_threads(4)
    device = torch.device("cpu")

    samples = collect_samples(DATA_DIR)
    labels = [lbl for _, lbl in samples]
    n_total = len(samples)
    n_tb = sum(labels)
    n_normal = n_total - n_tb
    print(f"Found {n_total} images (Normal={n_normal}, TB={n_tb})")

    # Stratified 70 / 15 / 15 split
    train_samples, temp_samples = train_test_split(
        samples, test_size=0.30, stratify=labels, random_state=SEED
    )
    temp_labels = [lbl for _, lbl in temp_samples]
    val_samples, test_samples = train_test_split(
        temp_samples, test_size=0.50, stratify=temp_labels, random_state=SEED
    )

    print(
        f"Splits -> train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}"
    )

    train_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=8),
            transforms.RandomAffine(degrees=0, translate=(0.04, 0.04), scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.12, contrast=0.12),
            transforms.ToTensor(),
            transforms.Normalize(mean=DEFAULT_MEAN, std=DEFAULT_STD),
        ]
    )
    eval_transform = build_eval_transform(image_size=IMAGE_SIZE)

    train_ds = ChestXRayDataset(train_samples, train_transform)
    val_ds = ChestXRayDataset(val_samples, eval_transform)
    test_ds = ChestXRayDataset(test_samples, eval_transform)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Class imbalance handling via pos_weight = num_normal / num_tb in training split
    train_tb = sum(lbl for _, lbl in train_samples)
    train_norm = len(train_samples) - train_tb
    pos_weight = torch.tensor([train_norm / max(1, train_tb)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    print(f"Using BCEWithLogitsLoss pos_weight={float(pos_weight.item()):.3f}")

    model, _ = build_mobilenet_v2(pretrained=True)
    model.to(device)

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_auc": [], "val_f1": []}
    best_score = -1.0
    best_state = None
    best_epoch = 0

    t_start = time.time()

    # Phase 1: Train classifier head with frozen backbone
    for param in model.features.parameters():
        param.requires_grad = False

    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = None
    total_epochs = HEAD_EPOCHS + FINETUNE_EPOCHS

    for epoch in range(1, total_epochs + 1):
        if epoch == HEAD_EPOCHS + 1:
            print("Unfreezing top MobileNetV2 feature blocks (features[11:]) for fine-tuning...")
            for idx, block in enumerate(model.features):
                if idx >= 11:
                    for param in block.parameters():
                        param.requires_grad = True
            optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad],
                lr=2.5e-4,
                weight_decay=1e-4,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=FINETUNE_EPOCHS, eta_min=2e-5
            )

        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x).squeeze(1)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * x.size(0)

        if scheduler is not None:
            scheduler.step()

        train_loss = running_loss / max(1, len(train_ds))
        val_res = evaluate_loader(model, val_loader, criterion, device)

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_res["loss"], 4))
        history["val_auc"].append(round(val_res["auc"], 4))
        history["val_f1"].append(round(val_res["f1"], 4))

        # Select best checkpoint by combined val AUC + F1 (breaking ties toward lower val loss)
        score = val_res["auc"] + val_res["f1"] - 0.05 * val_res["loss"]
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"Epoch {epoch:02d}/{total_epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_res['loss']:.4f} | val_acc={val_res['accuracy']:.3f} | "
            f"val_f1={val_res['f1']:.3f} | val_auc={val_res['auc']:.3f}"
        )

    train_seconds = time.time() - t_start
    assert best_state is not None
    model.load_state_dict(best_state)

    # Calibrate decision threshold strictly on validation set (never touching test set)
    val_best = evaluate_loader(model, val_loader, criterion, device, threshold=0.5)
    best_thresh = 0.5
    best_val_bal_acc = -1.0
    for cand in np.linspace(0.35, 0.70, 36):
        preds = (val_best["y_prob"] >= cand).astype(int)
        cm_val = confusion_matrix(val_best["y_true"], preds, labels=[0, 1])
        tn, fp, fn, tp = cm_val.ravel()
        sens = tp / max(1, tp + fn)
        spec = tn / max(1, tn + fp)
        bal_acc = 0.5 * (sens + spec)
        if bal_acc > best_val_bal_acc or (
            abs(bal_acc - best_val_bal_acc) < 1e-6 and abs(cand - 0.5) < abs(best_thresh - 0.5)
        ):
            best_val_bal_acc = bal_acc
            best_thresh = float(round(float(cand), 3))
    print(f"Validation-calibrated threshold={best_thresh:.3f} (val balanced_acc={best_val_bal_acc:.3f})")

    # Final honest evaluation on held-out test split
    test_res = evaluate_loader(model, test_loader, criterion, device, threshold=best_thresh)
    print("\n=== HELD-OUT TEST EVALUATION ===")
    print(
        f"Accuracy={test_res['accuracy']:.4f}, Precision={test_res['precision']:.4f}, "
        f"Recall={test_res['recall']:.4f}, F1={test_res['f1']:.4f}, AUC={test_res['auc']:.4f}"
    )
    print(f"Confusion Matrix [Normal=0, TB=1]: {test_res['confusion_matrix']}")

    # Save checkpoint
    checkpoint = {
        "state_dict": best_state,
        "arch": "mobilenet_v2",
        "image_size": IMAGE_SIZE,
        "threshold": best_thresh,
        "class_names": ["Normal", "TB"],
        "mean": DEFAULT_MEAN,
        "std": DEFAULT_STD,
        "best_epoch": best_epoch,
    }
    torch.save(checkpoint, WEIGHTS_PATH)
    size_mb = WEIGHTS_PATH.stat().st_size / (1024 * 1024)
    print(f"Saved model weights to {WEIGHTS_PATH} ({size_mb:.2f} MB)")

    # Save plots & sample test images
    save_evaluation_plot(history, test_res, PLOT_PATH)
    exported_samples = export_sample_test_images(test_samples)

    dataset_manifest = {}
    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            dataset_manifest = json.load(f)

    metrics_payload = {
        "architecture": "MobileNetV2 (ImageNet pretrained, fine-tuned on CPU)",
        "image_size": IMAGE_SIZE,
        "seed": SEED,
        "epochs_total": total_epochs,
        "best_epoch": best_epoch,
        "training_seconds": round(train_seconds, 2),
        "weights_size_mb": round(size_mb, 2),
        "threshold": best_thresh,
        "pos_weight": round(float(pos_weight.item()), 4),
        "dataset": {
            "total_images": n_total,
            "normal_images": n_normal,
            "tb_images": n_tb,
            "splits": {
                "train": len(train_samples),
                "val": len(val_samples),
                "test": len(test_samples),
            },
            "sources": dataset_manifest.get("sources", []),
        },
        "test_metrics": {
            "accuracy": round(test_res["accuracy"], 4),
            "precision": round(test_res["precision"], 4),
            "recall": round(test_res["recall"], 4),
            "f1": round(test_res["f1"], 4),
            "auc": round(test_res["auc"], 4),
            "confusion_matrix": test_res["confusion_matrix"],
            "labels": ["Normal", "TB"],
        },
        "history": history,
        "sample_test_images": exported_samples,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"Saved metrics to {METRICS_PATH} and plots to {PLOT_PATH}")


if __name__ == "__main__":
    train()

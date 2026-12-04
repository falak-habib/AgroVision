"""
Two-stage transfer learning trainer for AgroVision Binary Leaf-Presence Classifiers.
Trains MobileNetV3-Small and EfficientNet-B0 with identical data splits,
preprocessing, augmentations, and reproducible controls.
"""

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

from backend.leaf_presence.training.dataset import (
    CLASS_TO_IDX,
    IDX_TO_CLASS,
    LeafPresenceDataset,
    load_manifest_rows,
)
from backend.leaf_presence.training.transforms import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_SIZE,
    get_eval_transforms,
    get_train_transforms,
)

SEED = 42
ROOT = Path(r"c:\Users\KIIT\Desktop\AgroVision")
LP_ROOT = ROOT / "backend" / "leaf_presence"
DATASETS_DIR = LP_ROOT / "datasets"
MANIFESTS_DIR = LP_ROOT / "manifests"
MODELS_DIR = LP_ROOT / "models"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(arch: str, pretrained: bool = True) -> nn.Module:
    """Build binary classifier from ImageNet-pretrained torchvision backbone."""
    if arch == "mobilenetv3_small":
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, 2)
        return model
    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, 2)
        return model
    raise ValueError(f"Unsupported architecture: {arch}")


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze feature extractor while keeping classifier head trainable."""
    for name, param in model.named_parameters():
        if name.startswith("classifier"):
            param.requires_grad = True
        else:
            param.requires_grad = trainable


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_probs: List[float] = []
    all_labels: List[int] = []

    for x, y, _meta in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        probs = torch.softmax(logits, dim=1)[:, 1]
        total_loss += float(loss.item()) * len(y)
        total_n += len(y)
        all_probs.extend(probs.cpu().tolist())
        all_labels.extend(y.cpu().tolist())

    probs_arr = np.asarray(all_probs, dtype=np.float64)
    labels_arr = np.asarray(all_labels, dtype=np.int64)
    preds_arr = (probs_arr >= 0.5).astype(np.int64)

    tp = int(np.sum((preds_arr == 1) & (labels_arr == 1)))
    tn = int(np.sum((preds_arr == 0) & (labels_arr == 0)))
    fp = int(np.sum((preds_arr == 1) & (labels_arr == 0)))
    fn = int(np.sum((preds_arr == 0) & (labels_arr == 1)))

    acc = (tp + tn) / max(total_n, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2 * prec * rec) / max(prec + rec, 1e-12)
    far = fp / max(fp + tn, 1)
    frr = fn / max(fn + tp, 1)

    return {
        "loss": round(total_loss / max(total_n, 1), 4),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "far_05": round(far, 4),
        "frr_05": round(frr, 4),
    }


def train_architecture(
    arch: str,
    stage1_epochs: int = 2,
    stage2_epochs: int = 8,
    batch_size: int = 32,
    patience: int = 3,
    seed: int = SEED,
    train_rows_override: List[Dict[str, str]] = None,
    val_rows_override: List[Dict[str, str]] = None,
    out_dir_override: Path = None,
) -> Dict[str, Any]:
    set_seed(seed)
    device = torch.device("cpu")

    train_rows = train_rows_override if train_rows_override is not None else load_manifest_rows(MANIFESTS_DIR / "train_manifest.csv")
    val_rows = val_rows_override if val_rows_override is not None else load_manifest_rows(MANIFESTS_DIR / "val_manifest.csv")

    train_ds = LeafPresenceDataset(train_rows, DATASETS_DIR, transform=get_train_transforms(INPUT_SIZE))
    val_ds = LeafPresenceDataset(val_rows, DATASETS_DIR, transform=get_eval_transforms(INPUT_SIZE))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Mild inverse-frequency class weights
    n_neg = sum(1 for r in train_rows if r["class_label"] == "NO_LEAF_PRESENT")
    n_pos = sum(1 for r in train_rows if r["class_label"] == "LEAF_PRESENT")
    total = n_neg + n_pos
    class_weights = torch.tensor([total / (2.0 * max(n_neg, 1)), total / (2.0 * max(n_pos, 1))], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model = build_model(arch, pretrained=True).to(device)

    out_dir = out_dir_override if out_dir_override is not None else (MODELS_DIR / arch)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "model.pt"

    history: List[Dict[str, Any]] = []
    best_val_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    t_start = time.perf_counter()

    def run_epoch(epoch_num: int, stage: int, optimizer: torch.optim.Optimizer) -> Tuple[float, Dict[str, Any]]:
        model.train()
        running_loss = 0.0
        n_seen = 0
        for x, y, _meta in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(y)
            n_seen += len(y)
        train_loss = round(running_loss / max(n_seen, 1), 4)
        val_metrics = evaluate_loader(model, val_loader, criterion, device)
        print(
            f"[{arch}] Stage {stage} Epoch {epoch_num}: "
            f"train_loss={train_loss:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['f1']:.4f} "
            f"val_far={val_metrics['far_05']:.4f} val_frr={val_metrics['frr_05']:.4f}"
        )
        return train_loss, val_metrics

    # Stage 1: Head warm-up (backbone frozen)
    set_backbone_trainable(model, trainable=False)
    opt_s1 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3, weight_decay=1e-4)
    for ep in range(1, stage1_epochs + 1):
        tr_loss, val_m = run_epoch(ep, stage=1, optimizer=opt_s1)
        history.append({"stage": 1, "epoch": ep, "train_loss": tr_loss, **val_m})
        if val_m["f1"] > best_val_f1:
            best_val_f1 = val_m["f1"]
            best_epoch = len(history)
            torch.save(model.state_dict(), ckpt_path)

    # Stage 2: Full fine-tuning with CosineAnnealingLR and early stopping
    set_backbone_trainable(model, trainable=True)
    opt_s2 = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s2, T_max=stage2_epochs)

    for ep in range(1, stage2_epochs + 1):
        tr_loss, val_m = run_epoch(ep, stage=2, optimizer=opt_s2)
        sched.step()
        history.append({"stage": 2, "epoch": ep, "train_loss": tr_loss, **val_m})
        if val_m["f1"] > best_val_f1:
            best_val_f1 = val_m["f1"]
            best_epoch = len(history)
            epochs_no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"[{arch}] Early stopping triggered after Stage 2 Epoch {ep}.")
                break

    elapsed_s = round(time.perf_counter() - t_start, 2)
    artifact = {
        "architecture": arch,
        "task": "binary_leaf_presence",
        "class_to_idx": CLASS_TO_IDX,
        "idx_to_class": IDX_TO_CLASS,
        "input_size": INPUT_SIZE,
        "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
        "selected_threshold": 0.5,  # Updated by evaluate.py after validation sweep
        "seed": seed,
        "training_config": {
            "stage1_epochs": stage1_epochs,
            "stage2_epochs": stage2_epochs,
            "batch_size": batch_size,
            "patience": patience,
            "stage1_lr": 1e-3,
            "stage2_lr": 1e-4,
            "weight_decay": 1e-4,
            "optimizer": "AdamW",
            "scheduler": "CosineAnnealingLR",
            "class_weights": [round(float(w), 4) for w in class_weights.tolist()],
            "train_samples": len(train_rows),
            "val_samples": len(val_rows),
        },
        "best_epoch": best_epoch,
        "best_val_f1_at_05": best_val_f1,
        "training_time_sec": elapsed_s,
        "history": history,
    }
    (out_dir / "artifact.json").write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["mobilenetv3_small", "efficientnet_b0", "all"], default="all")
    parser.add_argument("--stage1-epochs", type=int, default=2)
    parser.add_argument("--stage2-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    targets = ["mobilenetv3_small", "efficientnet_b0"] if args.arch == "all" else [args.arch]
    for arch in targets:
        train_architecture(
            arch=arch,
            stage1_epochs=args.stage1_epochs,
            stage2_epochs=args.stage2_epochs,
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()

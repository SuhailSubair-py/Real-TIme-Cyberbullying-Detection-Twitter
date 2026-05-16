"""
Train a high-recall hate/bullying image classifier.

Default: Hugging Face CLIP vision encoder (openai/clip-vit-base-patch32) + linear head.
Optional: --legacy-resnet for previous ResNet18 checkpoints.

Expects ImageFolder layout:
  split_root/train/{bullying,non_bullying}
  split_root/val/{bullying,non_bullying}
  split_root/test/{bullying,non_bullying}

Class indices (ImageFolder sorted names): 0=bullying, 1=non_bullying.
Server /predict-image uses P(bullying)=softmax[:,0].
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets

from image_classifier_arch import (
    DEFAULT_CLIP_MODEL_ID,
    build_clip_transforms,
    build_imagenet_transforms,
    build_model,
)


@dataclass
class Metrics:
    loss: float
    precision: float
    recall: float
    f1: float
    pr_auc: float
    tp: int
    fp: int
    tn: int
    fn: int


def confusion_counts(y_true: list[int], y_pred: list[int]) -> tuple[int, int, int, int]:
    tp = fp = tn = fn = 0
    for t, p in zip(y_true, y_pred):
        if t == 1 and p == 1:
            tp += 1
        elif t == 0 and p == 1:
            fp += 1
        elif t == 0 and p == 0:
            tn += 1
        elif t == 1 and p == 0:
            fn += 1
    return tp, fp, tn, fn


def pr_auc_from_scores(y_true: list[int], y_score: list[float]) -> float:
    if not y_true:
        return 0.0
    points: list[tuple[float, float]] = []
    for thr_i in range(0, 101):
        thr = thr_i / 100.0
        pred = [1 if s >= thr else 0 for s in y_score]
        tp, fp, _, fn = confusion_counts(y_true, pred)
        precision = tp / (tp + fp + 1e-9)
        recall = tp / (tp + fn + 1e-9)
        points.append((recall, precision))
    points = sorted(points, key=lambda x: x[0])
    auc = 0.0
    for i in range(1, len(points)):
        x1, y1 = points[i - 1]
        x2, y2 = points[i]
        auc += (x2 - x1) * ((y1 + y2) / 2.0)
    return float(max(0.0, min(1.0, auc)))


def metrics_from_scores(y_true: list[int], y_score: list[float], threshold: float, loss: float) -> Metrics:
    y_pred = [1 if s >= threshold else 0 for s in y_score]
    tp, fp, tn, fn = confusion_counts(y_true, y_pred)
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = (2 * precision * recall) / (precision + recall + 1e-9)
    pr_auc = pr_auc_from_scores(y_true, y_score)
    return Metrics(
        loss=float(loss),
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        pr_auc=float(pr_auc),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
    )


def tune_threshold_high_recall(y_true: list[int], y_score: list[float], target_recall: float) -> tuple[float, dict]:
    best_thr = 0.5
    best_precision = -1.0
    best_f1 = -1.0
    best_stats: dict = {}

    for thr_i in range(40, 96):
        thr = thr_i / 100.0
        pred = [1 if s >= thr else 0 for s in y_score]
        tp, fp, tn, fn = confusion_counts(y_true, pred)
        precision = tp / (tp + fp + 1e-9)
        recall = tp / (tp + fn + 1e-9)
        f1 = (2 * precision * recall) / (precision + recall + 1e-9)
        if recall + 1e-6 >= target_recall and precision > best_precision:
            best_precision = precision
            best_thr = thr
            best_f1 = f1
            best_stats = {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "recall": recall, "precision": precision, "f1": f1}
        elif best_precision < 0 and f1 > best_f1:
            best_f1 = f1
            best_thr = thr
            best_stats = {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "recall": recall, "precision": precision, "f1": f1}

    if best_precision < 0:
        for thr_i in range(40, 96):
            thr = thr_i / 100.0
            pred = [1 if s >= thr else 0 for s in y_score]
            tp, fp, tn, fn = confusion_counts(y_true, pred)
            precision = tp / (tp + fp + 1e-9)
            recall = tp / (tp + fn + 1e-9)
            f1 = (2 * precision * recall) / (precision + recall + 1e-9)
            if f1 > best_f1:
                best_f1 = f1
                best_thr = thr
                best_stats = {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "recall": recall, "precision": precision, "f1": f1}

    return best_thr, best_stats


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, list[int], list[float]]:
    model.eval()
    total_loss = 0.0
    y_true: list[int] = []
    y_score: list[float] = []
    with torch.no_grad():
        for x, target in loader:
            x = x.to(device)
            target = target.to(device)
            logits = model(x)
            loss = criterion(logits, target)
            total_loss += loss.item() * x.size(0)
            probs = torch.softmax(logits, dim=-1)
            p_bully = probs[:, 0]
            # y=1 means bullying (ImageFolder class 0)
            y_true.extend((target == 0).long().cpu().tolist())
            y_score.extend(p_bully.cpu().tolist())
    n = max(1, len(loader.dataset))
    return total_loss / n, y_true, y_score


def train_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device) -> float:
    model.train()
    total_loss = 0.0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
    return total_loss / max(1, len(loader.dataset))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train image bullying/hate classifier (CLIP or legacy ResNet18)")
    parser.add_argument("--split-root", required=True, help="Path containing train/val/test")
    parser.add_argument("--output-dir", default=".", help="Where to save image_model artifacts")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--target-recall", type=float, default=0.90)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=int(os.environ.get("TRAIN_NUM_WORKERS", "2")))
    parser.add_argument(
        "--clip-model-id",
        type=str,
        default=DEFAULT_CLIP_MODEL_ID,
        help="HF model id for CLIP vision (ignored with --legacy-resnet)",
    )
    parser.add_argument(
        "--legacy-resnet",
        action="store_true",
        help="Train ResNet18 + fc with ImageNet transforms instead of CLIP",
    )
    parser.add_argument(
        "--freeze-clip-backbone",
        action="store_true",
        help="Freeze CLIP vision weights; train only the linear head",
    )
    parser.add_argument(
        "--non-bullying-loss-weight",
        type=float,
        default=1.0,
        help="Multiplier on loss weight for class non_bullying (index 1). Typical 1.0–1.5.",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    split_root = Path(args.split_root).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    for sub in ("train", "val", "test"):
        p = split_root / sub
        if not p.is_dir():
            raise FileNotFoundError(
                f"Missing split folder: {p}\n"
                f"Expected ImageFolder layout:\n"
                f"  {split_root}/train/{{bullying,non_bullying}}/...\n"
                f"  {split_root}/val/{{bullying,non_bullying}}/...\n"
                f"  {split_root}/test/{{bullying,non_bullying}}/...\n"
                "Create splits with prepare_image_dataset.py or prepare_manual_training.ps1 "
                "(see IMAGE_MODEL_TRAINING.md)."
            )

    if args.legacy_resnet:
        train_tf, eval_tf = build_imagenet_transforms(args.image_size)
        train_arch = "resnet18"
        clip_model_id = None
        encoder_type = "resnet18"
    else:
        train_tf, eval_tf = build_clip_transforms(args.image_size)
        train_arch = args.clip_model_id
        clip_model_id = args.clip_model_id
        encoder_type = "clip"

    train_ds = datasets.ImageFolder(split_root / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(split_root / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(split_root / "test", transform=eval_tf)
    if set(train_ds.class_to_idx.keys()) != {"bullying", "non_bullying"}:
        raise ValueError(f"Expected classes bullying/non_bullying, got {train_ds.class_to_idx}")
    if train_ds.class_to_idx != val_ds.class_to_idx or train_ds.class_to_idx != test_ds.class_to_idx:
        raise ValueError("train/val/test class_to_idx mismatch")

    nw = max(0, args.num_workers)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=nw, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw, pin_memory=(device.type == "cuda"))

    model = build_model(
        train_arch,
        clip_model_id,
        device,
        legacy_resnet_pretrained=args.legacy_resnet,
        freeze_clip_vision=args.freeze_clip_backbone,
    )
    vision_hidden = int(model.fc.in_features)

    labels = [y for _, y in train_ds.samples]
    class_counts = [sum(1 for y in labels if y == i) for i in range(2)]
    weights = torch.tensor(
        [len(labels) / max(1, class_counts[0]), len(labels) / max(1, class_counts[1])],
        dtype=torch.float32,
        device=device,
    )
    if args.non_bullying_loss_weight != 1.0:
        weights[1] = weights[1] * float(args.non_bullying_loss_weight)
    print(
        f"class_counts bullying={class_counts[0]} non_bullying={class_counts[1]} "
        f"loss_weights={weights[0].item():.4f},{weights[1].item():.4f}",
        flush=True,
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_state = None
    best_score = -1.0
    best_epoch = 0
    no_improve = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, y_true, y_score = evaluate_epoch(model, val_loader, criterion, device)
        threshold, th_stats = tune_threshold_high_recall(y_true, y_score, args.target_recall)
        metrics = metrics_from_scores(y_true, y_score, threshold=threshold, loss=val_loss)
        score = metrics.recall * 0.7 + metrics.pr_auc * 0.3
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "threshold": threshold,
            "precision": metrics.precision,
            "recall": metrics.recall,
            "f1": metrics.f1,
            "pr_auc": metrics.pr_auc,
            "confusion": {"tp": metrics.tp, "fp": metrics.fp, "tn": metrics.tn, "fn": metrics.fn},
            "threshold_stats": th_stats,
        })
        print(
            f"epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"thr={threshold:.2f} precision={metrics.precision:.4f} recall={metrics.recall:.4f} pr_auc={metrics.pr_auc:.4f}",
            flush=True,
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch
            no_improve = 0
            best_state = {
                "model": model.state_dict(),
                "class_to_idx": train_ds.class_to_idx,
                "arch": train_arch,
                "encoder_type": encoder_type,
                "clip_model_id": clip_model_id,
                "vision_hidden_size": vision_hidden,
                "image_size": args.image_size,
                "threshold": float(threshold),
                "target_recall": float(args.target_recall),
                "best_epoch": epoch,
                "score": float(score),
                "created_at": int(time.time()),
                "positive_class": "bullying",
                "positive_class_index": 0,
            }
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch} (patience={args.patience})", flush=True)
                break

    if best_state is None:
        raise RuntimeError("No model state captured during training")

    model.load_state_dict(best_state["model"])
    threshold = float(best_state["threshold"])
    test_loss, test_true, test_score = evaluate_epoch(model, test_loader, criterion, device)
    test_metrics = metrics_from_scores(test_true, test_score, threshold, test_loss)

    model_path = out_dir / "image_model.pth"
    torch.save(best_state, model_path)

    metadata = {
        "model_path": str(model_path),
        "arch": train_arch,
        "encoder_type": encoder_type,
        "clip_model_id": clip_model_id,
        "vision_hidden_size": vision_hidden,
        "image_size": args.image_size,
        "threshold": threshold,
        "target_recall": args.target_recall,
        "best_epoch": best_epoch,
        "val_selection_score": best_score,
        "positive_class_index": int(best_state.get("positive_class_index", 0)),
        "test_metrics": {
            "loss": test_metrics.loss,
            "precision": test_metrics.precision,
            "recall": test_metrics.recall,
            "f1": test_metrics.f1,
            "pr_auc": test_metrics.pr_auc,
            "tp": test_metrics.tp,
            "fp": test_metrics.fp,
            "tn": test_metrics.tn,
            "fn": test_metrics.fn,
        },
        "history": history,
    }
    metadata_path = out_dir / "image_model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nTraining complete", flush=True)
    print(json.dumps({
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
        "threshold": threshold,
        "test_recall": test_metrics.recall,
        "test_precision": test_metrics.precision,
        "test_pr_auc": test_metrics.pr_auc,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()

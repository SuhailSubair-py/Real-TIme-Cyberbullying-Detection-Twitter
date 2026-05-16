"""
Evaluate image classifier (CLIP or legacy ResNet18): threshold search on val (max precision, recall >= min),
then test at selected threshold.

Probabilities: logits -> torch.sigmoid (single logit) or sigmoid(logit0 - logit1) for 2-class CE head.
Positive class: bullying (ImageFolder index 0) -> y_true=1.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_curve, precision_score, recall_score
from torch.utils.data import DataLoader
from torchvision import datasets

from image_classifier_arch import (
    build_and_load_from_train_checkpoint,
    build_clip_transforms,
    build_imagenet_transforms,
    is_clip_arch,
    merge_arch_metadata,
)


def load_model_for_eval(model_path: Path, metadata: dict, device: torch.device) -> nn.Module:
    loaded = torch.load(model_path, map_location=device, weights_only=False)
    if not isinstance(loaded, dict):
        raise ValueError("Unsupported checkpoint format")
    model = build_and_load_from_train_checkpoint(loaded, device)
    model.eval()
    return model


def probs_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """P(offensive / bullying). Supports (N,1) or (N,2) heads."""
    if logits.dim() == 1:
        return torch.sigmoid(logits)
    if logits.shape[-1] == 1:
        return torch.sigmoid(logits.squeeze(-1))
    if logits.shape[-1] == 2:
        return torch.sigmoid(logits[:, 0] - logits[:, 1])
    raise ValueError(f"Unexpected logits shape: {logits.shape}")


def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    y_true_list: list[int] = []
    prob_list: list[float] = []
    total_loss = 0.0
    n_samples = 0
    with torch.no_grad():
        for x, target in loader:
            x = x.to(device)
            target = target.to(device)
            logits = model(x)
            loss = criterion(logits, target)
            bs = x.size(0)
            total_loss += loss.item() * bs
            n_samples += bs
            probs = probs_from_logits(logits)
            y_true_list.extend((target == 0).long().cpu().numpy().tolist())
            prob_list.extend(probs.cpu().numpy().tolist())
    mean_loss = total_loss / max(1, n_samples)
    return mean_loss, np.asarray(y_true_list, dtype=np.int64), np.asarray(prob_list, dtype=np.float64)


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tp, fp, tn, fn


def plot_pr_curve(y_true: np.ndarray, probs: np.ndarray, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    precision, recall, _ = precision_recall_curve(y_true, probs)
    plt.figure(figsize=(6, 4))
    plt.plot(recall, precision, drawstyle="steps-post")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall curve (validation)")
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=120)
    plt.close()


def plot_precision_vs_threshold(thresholds: list[float], precisions: list[float], out_path: Path) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 4))
    plt.plot(thresholds, precisions, marker=".", markersize=2)
    plt.xlabel("Threshold")
    plt.ylabel("Precision (validation)")
    plt.title("Precision vs threshold")
    plt.xlim(min(thresholds), max(thresholds))
    plt.ylim(0.0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=120)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Val threshold search (max precision, recall≥min), then test")
    parser.add_argument("--split-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--metadata-path", type=Path, default=None)
    parser.add_argument("--out-report", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--min-recall", type=float, default=0.90, help="Pick threshold on val with recall>=this")
    parser.add_argument("--plots-dir", type=Path, default=None)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--export-error-path-lists", type=Path, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    meta: dict = {}
    if args.metadata_path and args.metadata_path.is_file():
        meta = json.loads(args.metadata_path.read_text(encoding="utf-8"))
    image_size = int(meta.get("image_size", 224))

    loaded_preview = torch.load(args.model_path.resolve(), map_location="cpu", weights_only=False)
    arch_guess, _ = merge_arch_metadata(
        loaded_preview if isinstance(loaded_preview, dict) else {},
        meta if meta else None,
    )
    _, eval_tf = (
        build_clip_transforms(image_size)
        if is_clip_arch(arch_guess)
        else build_imagenet_transforms(image_size)
    )

    split_root = Path(args.split_root).resolve()
    val_dir = split_root / "val"
    test_dir = split_root / "test"
    if not val_dir.is_dir():
        raise FileNotFoundError(f"Missing validation set: {val_dir}")
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Missing test set: {test_dir}")

    val_ds = datasets.ImageFolder(val_dir, transform=eval_tf)
    test_ds = datasets.ImageFolder(test_dir, transform=eval_tf)
    nw = max(0, args.num_workers)
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=nw,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=nw,
        pin_memory=(device.type == "cuda"),
    )

    model = load_model_for_eval(args.model_path.resolve(), meta, device)
    criterion = nn.CrossEntropyLoss()

    loss_val, y_true_val, prob_val = collect_predictions(model, val_loader, device, criterion)
    print(f"Validation mean loss: {loss_val:.6f}, n={len(y_true_val)}", flush=True)

    thresholds = np.arange(0.10, 0.95 + 0.0001, 0.01)
    rows: list[dict] = []
    precisions_for_plot: list[float] = []

    for t in thresholds:
        t = float(round(float(t), 2))
        pred = (prob_val >= t).astype(np.int64)
        tp, fp, tn, fn = confusion_counts(y_true_val, pred)
        prec = float(precision_score(y_true_val, pred, zero_division=0))
        rec = float(recall_score(y_true_val, pred, zero_division=0))
        precisions_for_plot.append(prec)
        rows.append({
            "threshold": t,
            "precision": prec,
            "recall": rec,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        })

    feasible = [r for r in rows if r["recall"] + 1e-12 >= args.min_recall]
    if feasible:
        best = max(feasible, key=lambda r: r["precision"])
        selection_note = f"max precision among thresholds with recall>={args.min_recall}"
    else:
        alt = max(rows, key=lambda r: r["recall"])
        best_candidates = [r for r in rows if r["recall"] == alt["recall"]]
        best = max(best_candidates, key=lambda r: r["precision"])
        selection_note = (
            f"WARNING: no threshold reached recall>={args.min_recall}; "
            f"fallback to threshold with highest recall (tie-break: precision)"
        )

    best_thr = float(best["threshold"])
    print("\n=== Threshold search (validation) ===", flush=True)
    print(selection_note, flush=True)
    print(f"Best threshold: {best_thr:.4f}", flush=True)
    print(f"  Precision: {best['precision']:.6f}", flush=True)
    print(f"  Recall:    {best['recall']:.6f}", flush=True)
    print(f"  TP={best['tp']}  FP={best['fp']}  TN={best['tn']}  FN={best['fn']}", flush=True)

    top5 = sorted(rows, key=lambda r: r["precision"], reverse=True)[:5]
    print("\nTop 5 thresholds by precision (validation):", flush=True)
    print(f"{'thr':>6}  {'precision':>10}  {'recall':>10}  {'TP':>8}  {'FP':>8}  {'TN':>8}  {'FN':>8}", flush=True)
    for r in top5:
        print(
            f"{r['threshold']:6.2f}  {r['precision']:10.6f}  {r['recall']:10.6f}  "
            f"{r['tp']:8d}  {r['fp']:8d}  {r['tn']:8d}  {r['fn']:8d}",
            flush=True,
        )

    plots_dir = args.plots_dir if args.plots_dir is not None else args.out_report.parent / "eval_plots"
    if not args.no_plots:
        pr_png = Path(plots_dir) / "precision_recall_curve_val.png"
        pt_png = Path(plots_dir) / "precision_vs_threshold_val.png"
        plot_pr_curve(y_true_val, prob_val, pr_png)
        plot_precision_vs_threshold([r["threshold"] for r in rows], precisions_for_plot, pt_png)
        print(f"\nSaved plots: {pr_png}\n           {pt_png}", flush=True)

    loss_test, y_true_test, prob_test = collect_predictions(model, test_loader, device, criterion)
    pred_test = (prob_test >= best_thr).astype(np.int64)
    tp_t, fp_t, tn_t, fn_t = confusion_counts(y_true_test, pred_test)
    prec_t = float(precision_score(y_true_test, pred_test, zero_division=0))
    rec_t = float(recall_score(y_true_test, pred_test, zero_division=0))
    f1_t = float((2 * prec_t * rec_t) / max(1e-12, (prec_t + rec_t)))

    print("\n=== Test set (selected threshold) ===", flush=True)
    print(f"Threshold: {best_thr:.4f}", flush=True)
    print(f"  Precision: {prec_t:.6f}", flush=True)
    print(f"  Recall:    {rec_t:.6f}", flush=True)
    print(f"  F1:        {f1_t:.6f}", flush=True)
    print(f"  TP={tp_t}  FP={fp_t}  TN={tn_t}  FN={fn_t}", flush=True)
    print(f"Mean loss (test): {loss_test:.6f}", flush=True)

    report = {
        "split_root": str(split_root),
        "device": str(device),
        "min_recall_constraint": args.min_recall,
        "selection_note": selection_note,
        "validation": {
            "n": len(y_true_val),
            "mean_loss": loss_val,
            "best_threshold": best_thr,
            "precision": best["precision"],
            "recall": best["recall"],
            "tp": best["tp"],
            "fp": best["fp"],
            "tn": best["tn"],
            "fn": best["fn"],
            "top5_by_precision": top5,
        },
        "test": {
            "n": len(y_true_test),
            "mean_loss": loss_test,
            "threshold": best_thr,
            "precision": prec_t,
            "recall": rec_t,
            "f1": f1_t,
            "tp": tp_t,
            "fp": fp_t,
            "tn": tn_t,
            "fn": fn_t,
        },
        "class_to_idx": val_ds.class_to_idx,
    }

    if args.export_error_path_lists:
        outd = Path(args.export_error_path_lists)
        outd.mkdir(parents=True, exist_ok=True)
        preds = (prob_test >= best_thr).astype(np.int64)
        fp_paths: list[str] = []
        fn_paths: list[str] = []
        for i, (path, _) in enumerate(test_ds.samples):
            t, p = int(y_true_test[i]), int(preds[i])
            if t == 0 and p == 1:
                fp_paths.append(str(path))
            if t == 1 and p == 0:
                fn_paths.append(str(path))
        (outd / "fp_paths.txt").write_text("\n".join(fp_paths), encoding="utf-8")
        (outd / "fn_paths.txt").write_text("\n".join(fn_paths), encoding="utf-8")
        report["error_lists_dir"] = str(outd.resolve())

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote report: {args.out_report}", flush=True)


if __name__ == "__main__":
    main()

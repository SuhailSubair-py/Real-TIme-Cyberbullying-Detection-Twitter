"""
Evaluate fine-tuned BERT text classifier on a labeled CSV (e.g. Data/text_splits/test.csv).

Reports accuracy, per-class precision/recall/F1, confusion matrix, ROC-AUC, PR-AUC,
and optional threshold sweep for the bullying probability (class 1).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_text_classifier(
    model_path: Path,
    device: torch.device,
    base_name: str | None,
    num_labels: int,
) -> tuple[torch.nn.Module, AutoTokenizer, int]:
    """Load checkpoint the same way as server.py."""
    import torch as T

    loaded = T.load(model_path, map_location=device, weights_only=False)
    resolved_base = base_name
    max_len = 512
    if isinstance(loaded, dict):
        resolved_base = resolved_base or loaded.get("bert_base") or loaded.get("BERT_BASE")
        num_labels = int(loaded.get("num_labels", num_labels))
        max_len = int(loaded.get("max_length", max_len))

    if resolved_base is None:
        try:
            from config import BERT_BASE as cfg_base

            resolved_base = cfg_base
        except ImportError:
            resolved_base = "bert-base-uncased"

    tokenizer = AutoTokenizer.from_pretrained(resolved_base)
    model = AutoModelForSequenceClassification.from_pretrained(resolved_base, num_labels=num_labels)
    model.to(device)

    if hasattr(loaded, "state_dict") and hasattr(loaded, "forward"):
        model = loaded  # type: ignore[assignment]
        model.to(device)
        model.eval()
        return model, tokenizer, max_len

    if not isinstance(loaded, dict):
        raise ValueError(f"Unrecognized checkpoint at {model_path}")

    if "model" in loaded and isinstance(loaded["model"], dict):
        state = loaded["model"]
    elif "state_dict" in loaded and isinstance(loaded["state_dict"], dict):
        state = loaded["state_dict"]
    else:
        meta = {"bert_base", "BERT_BASE", "num_labels", "max_length", "val_accuracy", "epochs"}
        maybe_state = {k: v for k, v in loaded.items() if k not in meta}
        if maybe_state and all(hasattr(v, "shape") for v in maybe_state.values()):
            state = maybe_state
        else:
            raise ValueError(f"Could not find weights dict in checkpoint {model_path}")

    load_result = model.load_state_dict(state, strict=False)
    if load_result.missing_keys:
        missing = set(load_result.missing_keys)
        if "classifier.weight" in missing and any("classifier" in k for k in state):
            new_state = {}
            for k, v in state.items():
                if k.startswith("bert.") or k in set(model.state_dict().keys()):
                    new_state[k] = v
                elif k in ("fc.weight",) or "linear.weight" in k:
                    new_state["classifier.weight"] = v
                elif k in ("fc.bias",) or "linear.bias" in k:
                    new_state["classifier.bias"] = v
            state = new_state
            model.load_state_dict(state, strict=False)
        if "classifier.weight" in state and hasattr(model, "classifier"):
            cw, sw = model.classifier.weight.data, state["classifier.weight"]
            if cw.shape == sw.shape:
                model.classifier.weight.data.copy_(sw)
        if "classifier.bias" in state and hasattr(model, "classifier"):
            cb, sb = model.classifier.bias.data, state["classifier.bias"]
            if cb.shape == sb.shape:
                model.classifier.bias.data.copy_(sb)

    model.eval()
    return model, tokenizer, max_len


def read_labeled_csv(path: Path) -> tuple[list[str], list[int]]:
    texts: list[str] = []
    labels: list[int] = []
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        r = csv.DictReader(f)
        if r.fieldnames is None or "text" not in r.fieldnames or "label" not in r.fieldnames:
            raise ValueError(f"Expected columns text, label in {path}")
        for row in r:
            t = (row.get("text") or "").strip()
            if not t:
                continue
            texts.append(t)
            labels.append(int(row["label"]))
    return texts, labels


class TextRowsDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int]) -> None:
        self.texts = texts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        return {"text": self.texts[idx], "label": self.labels[idx]}


def collate_tokenize(tokenizer, max_length: int):
    def _collate(batch: list[dict]) -> dict:
        texts = [b["text"] for b in batch]
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc["labels"] = labels
        return enc

    return _collate


@torch.no_grad()
def collect_probs(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    y_list: list[int] = []
    p1_list: list[float] = []
    for batch in loader:
        labels = batch.pop("labels").to(device)
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits
        probs = torch.softmax(logits, dim=-1)[:, 1]
        y_list.extend(labels.cpu().numpy().tolist())
        p1_list.extend(probs.cpu().numpy().tolist())
    return np.asarray(y_list, dtype=np.int64), np.asarray(p1_list, dtype=np.float64)


def metrics_at_threshold(y_true: np.ndarray, p_bullying: np.ndarray, thr: float) -> dict:
    thr = float(thr)
    y_pred = (p_bullying >= thr).astype(np.int64)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    return {
        "threshold": thr,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_bullying": float(p),
        "recall_bullying": float(r),
        "f1_bullying": float(f1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate BERT text_model.pt on a labeled CSV split.")
    ap.add_argument(
        "--model-path",
        type=Path,
        default=Path(__file__).resolve().parent / "text_model.pt",
    )
    ap.add_argument(
        "--csv",
        type=Path,
        default=_repo_root() / "Data" / "text_splits" / "test.csv",
        help="Labeled split (columns: text, label). Default: held-out test set.",
    )
    ap.add_argument(
        "--out-report",
        type=Path,
        default=Path(__file__).resolve().parent / "eval_reports" / "text_eval_report.json",
    )
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--bert-base", type=str, default=None, help="Override base name if not in checkpoint.")
    ap.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda | cuda:0 ...")
    args = ap.parse_args()

    if not args.model_path.is_file():
        raise FileNotFoundError(
            f"No checkpoint at {args.model_path}. Train first: py -3 train_text_model.py"
        )
    if not args.csv.is_file():
        raise FileNotFoundError(f"No labeled CSV at {args.csv}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    texts, labels = read_labeled_csv(args.csv)
    if not texts:
        raise ValueError("No rows in CSV")

    try:
        from config import NUM_LABELS as cfg_nl
    except ImportError:
        cfg_nl = 2

    model, tokenizer, max_len = load_text_classifier(
        args.model_path,
        device,
        args.bert_base,
        int(os.environ.get("NUM_LABELS", str(cfg_nl))),
    )

    ds = TextRowsDataset(texts, labels)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_tokenize(tokenizer, max_len),
        num_workers=0,
    )

    y_true, p1 = collect_probs(model, loader, device)
    y_pred = (p1 >= 0.5).astype(np.int64)

    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=[0, 1], zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["not_bullying (0)", "bullying (1)"],
        digits=4,
        zero_division=0,
    )

    try:
        roc = float(roc_auc_score(y_true, p1))
        fpr, tpr, roc_thr = roc_curve(y_true, p1)
        roc_curve_payload = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "thresholds": roc_thr.tolist(),
        }
    except ValueError:
        roc = float("nan")
        roc_curve_payload = None

    try:
        pr_auc = float(average_precision_score(y_true, p1))
    except ValueError:
        pr_auc = float("nan")

    threshold_grid = [float(round(t, 2)) for t in np.linspace(0.05, 0.95, 19)]
    sweep = [metrics_at_threshold(y_true, p1, t) for t in threshold_grid]
    best_f1_row = dict(max(sweep, key=lambda d: d["f1_bullying"]))

    summary = {
        "model_path": str(args.model_path.resolve()),
        "eval_csv": str(args.csv.resolve()),
        "device": str(device),
        "n_examples": int(len(y_true)),
        "class_counts_true": {"not_bullying_0": int((y_true == 0).sum()), "bullying_1": int((y_true == 1).sum())},
        "decision_rule": "predict bullying if P(class 1) >= 0.5 (same as argmax for binary softmax)",
        "accuracy": float(acc),
        "roc_auc": roc,
        "pr_auc_average_precision": pr_auc,
        "per_class": {
            "not_bullying_0": {
                "precision": float(prec[0]),
                "recall": float(rec[0]),
                "f1": float(f1[0]),
                "support": int(sup[0]),
            },
            "bullying_1": {
                "precision": float(prec[1]),
                "recall": float(rec[1]),
                "f1": float(f1[1]),
                "support": int(sup[1]),
            },
        },
        "confusion_matrix": {
            "labels_row_true_col_pred": ["pred_0", "pred_1"],
            "matrix": cm.tolist(),
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
        "classification_report_text": report,
        "threshold_sweep_f1_bullying": sweep,
        "best_threshold_on_grid_by_f1_bullying": best_f1_row,
    }
    if roc_curve_payload is not None:
        summary["roc_curve"] = roc_curve_payload

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(report)
    print(f"accuracy={acc:.4f}  roc_auc={roc:.4f}  pr_auc={pr_auc:.4f}")
    print(f"confusion [tn fp; fn tp]:\n{cm}")
    print(f"Report written to {args.out_report}")
    print(f"Best P(bullying) threshold on grid (by F1 bullying): {best_f1_row}")


if __name__ == "__main__":
    main()

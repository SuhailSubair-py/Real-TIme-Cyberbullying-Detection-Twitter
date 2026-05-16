"""
Fine-tune BERT (binary) on train.csv / val.csv from prepare_text_dataset.py.

Saves state dict compatible with server.py (label 1 = bullying).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def read_split(path: Path) -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        r = csv.DictReader(f)
        if r.fieldnames is None or "text" not in r.fieldnames or "label" not in r.fieldnames:
            raise ValueError(f"Expected columns text, label in {path}")
        for row in r:
            t = (row.get("text") or "").strip()
            if not t:
                continue
            rows.append((t, int(row["label"])))
    return rows


class TweetDataset(Dataset):
    def __init__(self, pairs: list[tuple[str, int]], tokenizer, max_length: int) -> None:
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        text, label = self.pairs[idx]
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
        )
        enc["labels"] = label
        return enc


@torch.no_grad()
def eval_accuracy(model, loader, device) -> float:
    model.eval()
    correct = 0
    total = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop("labels")
        logits = model(**batch).logits
        pred = logits.argmax(dim=-1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
    return correct / max(total, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train BERT text classifier on prepared CSV splits.")
    ap.add_argument(
        "--split-dir",
        type=Path,
        default=_repo_root() / "Data" / "text_splits",
        help="Directory containing train.csv and val.csv",
    )
    ap.add_argument(
        "--output-path",
        type=Path,
        default=Path(__file__).resolve().parent / "text_model.pt",
        help="Where to save the checkpoint dict",
    )
    ap.add_argument("--base-model", type=str, default="bert-base-uncased")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    train_path = args.split_dir / "train.csv"
    val_path = args.split_dir / "val.csv"
    if not train_path.is_file() or not val_path.is_file():
        raise FileNotFoundError(
            f"Missing {train_path} or {val_path}. Run: py -3 backend/prepare_text_dataset.py"
        )

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_pairs = read_split(train_path)
    val_pairs = read_split(val_path)
    if not train_pairs:
        raise ValueError("No training rows")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(args.base_model, num_labels=2)
    model.to(device)

    train_ds = TweetDataset(train_pairs, tokenizer, args.max_length)
    val_ds = TweetDataset(val_pairs, tokenizer, args.max_length)
    collator = DataCollatorWithPadding(tokenizer)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator, num_workers=0
    )

    steps_per_epoch = max(len(train_loader), 1)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    no_decay = ["bias", "LayerNorm.weight"]
    grouped = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = AdamW(grouped, lr=args.lr)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    best_val = -1.0
    best_state = None
    model.train()
    for epoch in range(args.epochs):
        running = 0.0
        n_batches = 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running += loss.item()
            n_batches += 1
        print(f"epoch {epoch + 1}/{args.epochs} mean_train_loss={running / max(n_batches, 1):.4f}")

        va = eval_accuracy(model, val_loader, device)
        print(f"epoch {epoch + 1} val_accuracy={va:.4f}")
        if va > best_val:
            best_val = va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.train()

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    payload = {
        "model": best_state,
        "bert_base": args.base_model,
        "num_labels": 2,
        "max_length": args.max_length,
        "val_accuracy": float(best_val),
        "epochs": args.epochs,
    }
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output_path)
    print(f"Saved {args.output_path} (best val_accuracy={best_val:.4f})")


if __name__ == "__main__":
    main()

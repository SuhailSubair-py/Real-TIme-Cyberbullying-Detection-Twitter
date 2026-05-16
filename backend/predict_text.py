"""
CLI helper: run the trained text model on new text.

Examples:
  python predict_text.py "go kill yourself"
  python predict_text.py --stdin
"""

from __future__ import annotations

import argparse
import sys

from server import predict


def main() -> None:
    ap = argparse.ArgumentParser(description="Predict bullying/not-bullying from text using backend/text_model.pt")
    ap.add_argument("text", nargs="?", help="Text to classify")
    ap.add_argument("--stdin", action="store_true", help="Read full text from stdin")
    args = ap.parse_args()

    if args.stdin:
        text = sys.stdin.read()
    else:
        text = args.text or ""

    is_bullying, confidence = predict(text)
    label = "bullying" if is_bullying else "not_bullying"
    print(f"{label}\tconfidence={confidence:.4f}")


if __name__ == "__main__":
    main()


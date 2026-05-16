"""
Export image_model.pth to ONNX for deployment.

This exports the *classifier* (takes a tensor image batch) rather than doing image preprocessing.

Example:
  python export_image_onnx.py --model-path image_model.pth --out exports/image_model.onnx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from image_classifier_arch import build_and_load_from_train_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description="Export trained image model to ONNX")
    ap.add_argument("--model-path", type=Path, default=Path("image_model.pth"))
    ap.add_argument("--metadata-path", type=Path, default=Path("image_model_metadata.json"))
    ap.add_argument("--out", type=Path, default=Path("exports/image_model.onnx"))
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--batch", type=int, default=1)
    args = ap.parse_args()

    device = torch.device("cpu")
    ckpt = torch.load(args.model_path.resolve(), map_location=device, weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError("Unsupported checkpoint format (expected dict)")
    model = build_and_load_from_train_checkpoint(ckpt, device)
    model.eval()

    image_size = 224
    if args.metadata_path.is_file():
        try:
            meta = json.loads(args.metadata_path.read_text(encoding="utf-8"))
            if meta.get("image_size") is not None:
                image_size = int(meta["image_size"])
        except Exception:
            pass
    if ckpt.get("image_size") is not None:
        image_size = int(ckpt["image_size"])

    dummy = torch.randn(args.batch, 3, image_size, image_size, dtype=torch.float32)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        args.out.as_posix(),
        input_names=["pixel_values"],
        output_names=["logits"],
        opset_version=int(args.opset),
        dynamic_axes={
            "pixel_values": {0: "batch"},
            "logits": {0: "batch"},
        },
    )
    print(f"Wrote: {args.out.resolve()}")


if __name__ == "__main__":
    main()


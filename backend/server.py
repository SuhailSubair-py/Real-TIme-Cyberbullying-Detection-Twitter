"""
Cyberbullying detection API (text + image).
Place text_model.pt in this folder. Optional: image_model.pth (+ image_model_metadata.json) for /predict-image.
"""
import os
import io
import base64
import json
from urllib.request import urlopen, Request
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Cyberbullying Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    text: str


class PredictResponse(BaseModel):
    isBullying: bool
    confidence: float
    source: str = "bert"


_model = None
_tokenizer = None
_image_model = None
_image_transform = None
_image_threshold = 0.5
_image_meta = {}


class ImagePredictRequest(BaseModel):
    image_base64: str | None = None
    image_url: str | None = None


class ImagePredictResponse(BaseModel):
    isBullying: bool
    confidence: float
    source: str = "image-model"
    error: str | None = None


def load_model():
    global _model, _tokenizer
    if _model is not None:
        return _model, _tokenizer

    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    model_path = os.path.join(os.path.dirname(__file__), "text_model.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. Place text_model.pt in the backend folder."
        )

    try:
        from config import BERT_BASE as cfg_base, NUM_LABELS as cfg_labels
    except ImportError:
        cfg_base, cfg_labels = "bert-base-uncased", 2
    base_name = os.environ.get("BERT_BASE", cfg_base)
    num_labels = int(os.environ.get("NUM_LABELS", str(cfg_labels)))

    _tokenizer = AutoTokenizer.from_pretrained(base_name)
    loaded = torch.load(model_path, map_location="cpu", weights_only=False)

    if hasattr(loaded, "state_dict") and hasattr(loaded, "forward"):
        model = loaded
    else:
        state = loaded if isinstance(loaded, dict) else loaded.state_dict()
        if isinstance(state, dict) and len(state) == 1 and "model" in state:
            state = state["model"]
        elif isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model = AutoModelForSequenceClassification.from_pretrained(base_name, num_labels=num_labels)
        model_keys = set(model.state_dict().keys())
        state_keys = set(state.keys())
        missing = model_keys - state_keys
        if "classifier.weight" in missing and any("classifier" in k for k in state_keys):
            new_state = {}
            for k, v in state.items():
                if k.startswith("bert.") or k in model_keys:
                    new_state[k] = v
                elif k == "fc.weight" or "linear.weight" in k:
                    new_state["classifier.weight"] = v
                elif k == "fc.bias" or "linear.bias" in k:
                    new_state["classifier.bias"] = v
            state = new_state
        load_result = model.load_state_dict(state, strict=False)
        if load_result.missing_keys and any("classifier" in k for k in load_result.missing_keys):
            if "classifier.weight" in state and hasattr(model, "classifier"):
                cw, sw = model.classifier.weight.data, state["classifier.weight"]
                if cw.shape == sw.shape:
                    model.classifier.weight.data.copy_(sw)
            if "classifier.bias" in state and hasattr(model, "classifier"):
                cb, sb = model.classifier.bias.data, state["classifier.bias"]
                if cb.shape == sb.shape:
                    model.classifier.bias.data.copy_(sb)
    model.eval()
    _model = model
    return _model, _tokenizer


def predict(text: str) -> tuple[bool, float]:
    if not text or len(text.strip()) < 3:
        return False, 0.0

    import torch

    model, tokenizer = load_model()
    inputs = tokenizer(
        text.strip()[:512],
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True,
    )
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
    bullying_prob = probs[0][1].item()
    is_bullying = bullying_prob >= 0.5
    confidence = bullying_prob if is_bullying else (1 - probs[0][0].item())
    return is_bullying, confidence


def load_image_model():
    global _image_model, _image_transform, _image_threshold, _image_meta
    if _image_model is not None:
        return _image_model, _image_transform, _image_threshold, _image_meta

    import torch
    from torchvision import models, transforms

    try:
        from config import IMAGE_MODEL_ARCH as cfg_arch, IMAGE_INPUT_SIZE as cfg_size
    except ImportError:
        cfg_arch, cfg_size = "resnet18", 224

    arch = os.environ.get("IMAGE_MODEL_ARCH", cfg_arch)
    image_size = int(os.environ.get("IMAGE_INPUT_SIZE", str(cfg_size)))
    model_path = os.path.join(os.path.dirname(__file__), "image_model.pth")
    metadata_path = os.path.join(os.path.dirname(__file__), "image_model_metadata.json")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Image model not found at {model_path}")

    if arch.lower() != "resnet18":
        raise ValueError(f"Unsupported IMAGE_MODEL_ARCH: {arch}")

    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)

    loaded = torch.load(model_path, map_location="cpu", weights_only=False)
    _image_threshold = 0.5
    _image_meta = {}
    eff_image_size = image_size
    pos_idx = 0
    if isinstance(loaded, dict) and "threshold" in loaded:
        _image_threshold = float(loaded.get("threshold", 0.5))
        eff_image_size = int(loaded.get("image_size", image_size))
        pos_idx = int(loaded.get("positive_class_index", 0))
        _image_meta = {
            "arch": loaded.get("arch", arch),
            "image_size": eff_image_size,
            "best_epoch": loaded.get("best_epoch"),
            "created_at": loaded.get("created_at"),
            "positive_class_index": pos_idx,
        }
    if os.path.exists(metadata_path):
        try:
            raw_meta = json.loads(open(metadata_path, "r", encoding="utf-8").read())
            _image_threshold = float(raw_meta.get("threshold", _image_threshold))
            if raw_meta.get("image_size") is not None:
                eff_image_size = int(raw_meta["image_size"])
            if raw_meta.get("positive_class_index") is not None:
                pos_idx = int(raw_meta["positive_class_index"])
            _image_meta.update({
                "threshold_source": "metadata_json",
                "target_recall": raw_meta.get("target_recall"),
                "model_path": raw_meta.get("model_path"),
                "image_size": eff_image_size,
                "positive_class_index": pos_idx,
            })
        except Exception:
            pass

    state = loaded if isinstance(loaded, dict) else loaded.state_dict()
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict):
        normalized = {}
        for k, v in state.items():
            nk = k[7:] if k.startswith("module.") else k
            normalized[nk] = v
        state = normalized
        if "classifier.weight" in state and "fc.weight" not in state:
            state["fc.weight"] = state["classifier.weight"]
        if "classifier.bias" in state and "fc.bias" not in state:
            state["fc.bias"] = state["classifier.bias"]

    model.load_state_dict(state, strict=False)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((eff_image_size, eff_image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    _image_model = model
    _image_transform = transform
    return _image_model, _image_transform, _image_threshold, _image_meta


def predict_image(image_bytes: bytes) -> tuple[bool, float]:
    import torch
    from PIL import Image

    model, transform, threshold, meta = load_image_model()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    x = transform(image).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=-1)
    idx = int(meta.get("positive_class_index", 0))
    idx = max(0, min(1, idx))
    p = probs[0][idx].item()
    other = 1 - idx
    confidence = p if is_bullying else probs[0][other].item()
    return is_bullying, confidence
@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(req: PredictRequest):
    try:
        is_bullying, confidence = predict(req.text)
        return PredictResponse(isBullying=is_bullying, confidence=confidence)
    except Exception as e:
        return PredictResponse(isBullying=False, confidence=0.0, source="error",)


@app.post("/predict-image", response_model=ImagePredictResponse)
def predict_image_endpoint(req: ImagePredictRequest):
    try:
        if req.image_base64:
            raw = req.image_base64.split(",", 1)[-1]
            image_bytes = base64.b64decode(raw)
        elif req.image_url:
            request = Request(
                req.image_url,
                headers={
                    "User-Agent": "Mozilla/5.0",
                    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
                    "Referer": req.image_url,
                },
            )
            with urlopen(request, timeout=8) as r:
                image_bytes = r.read()
        else:
            return ImagePredictResponse(isBullying=False, confidence=0.0, source="image-model")

        is_bullying, confidence = predict_image(image_bytes)
        _, _, threshold, meta = load_image_model()
        source = "image-model"
        if meta.get("best_epoch") is not None:
            source = f"image-model:e{meta.get('best_epoch')}"
        source = f"{source}:thr{threshold:.2f}"
        return ImagePredictResponse(isBullying=is_bullying, confidence=confidence, source=source)
    except Exception as e:
        return ImagePredictResponse(
            isBullying=False,
            confidence=0.0,
            source="image-model-error",
            error=f"{type(e).__name__}: {str(e)[:200]}"
        )


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

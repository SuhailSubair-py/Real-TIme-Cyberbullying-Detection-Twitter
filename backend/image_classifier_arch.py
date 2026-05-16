"""
Shared image classifier architectures: CLIP vision encoder + linear head (primary),
legacy ResNet18 + fc (checkpoint compatibility).

Inference and training both use bullying = class index 0, logits shape [B, 2].
Multimodal stacks can rely on metadata: encoder_type, clip_model_id, vision_hidden_size.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models, transforms

DEFAULT_CLIP_MODEL_ID = "openai/clip-vit-base-patch32"

# HF CLIPImageProcessor normalization (OpenAI CLIP)
CLIP_MEAN = (0.48145466, 0.4588275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def is_clip_arch(arch: str | None) -> bool:
    if not arch:
        return False
    a = arch.lower()
    return "clip" in a or arch.startswith("openai/")


class CLIPBullyingClassifier(nn.Module):
    """CLIP ViT image encoder + linear classifier for bullying vs non_bullying."""

    def __init__(self, model_id: str = DEFAULT_CLIP_MODEL_ID, freeze_vision: bool = False):
        super().__init__()
        from transformers import CLIPModel

        self.model_id = model_id
        self.clip = CLIPModel.from_pretrained(model_id)
        dim = int(self.clip.config.projection_dim)
        self.fc = nn.Linear(dim, 2)
        if freeze_vision:
            for p in self.clip.vision_model.parameters():
                p.requires_grad = False
        for p in self.clip.text_model.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Use vision_model + visual_projection explicitly for compatibility across
        # transformers versions (some versions return a BaseModelOutput from
        # get_image_features instead of a tensor).
        out = self.clip.vision_model(pixel_values=x, return_dict=True)
        pooled = getattr(out, "pooler_output", None)
        if pooled is None:
            pooled = out.last_hidden_state[:, 0, :]
        image_features = self.clip.visual_projection(pooled)
        return self.fc(image_features)


def build_clip_transforms(image_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop((image_size, image_size), scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN, CLIP_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN, CLIP_STD),
    ])
    return train_tf, eval_tf


def build_imagenet_transforms(image_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    """Legacy ResNet/ImageNet preprocessing."""
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop((image_size, image_size), scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return train_tf, eval_tf


def normalize_checkpoint_state(state: dict) -> dict:
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        return {}
    normalized = {}
    for k, v in state.items():
        nk = k[7:] if k.startswith("module.") else k
        normalized[nk] = v
    if "classifier.weight" in normalized and "fc.weight" not in normalized:
        normalized["fc.weight"] = normalized["classifier.weight"]
    if "classifier.bias" in normalized and "fc.bias" not in normalized:
        normalized["fc.bias"] = normalized["classifier.bias"]
    return normalized


def build_model(
    arch: str,
    clip_model_id: str | None,
    device: torch.device,
    *,
    legacy_resnet_pretrained: bool = False,
    freeze_clip_vision: bool = False,
) -> nn.Module:
    arch_l = (arch or "").lower()
    if arch_l == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if legacy_resnet_pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 2)
        return m.to(device)
    if is_clip_arch(arch):
        mid = clip_model_id or DEFAULT_CLIP_MODEL_ID
        return CLIPBullyingClassifier(mid, freeze_vision=freeze_clip_vision).to(device)
    raise ValueError(f"Unsupported image arch: {arch}")


def load_model_weights(model: nn.Module, normalized_state: dict) -> None:
    model.load_state_dict(normalized_state, strict=False)


def infer_arch_from_state_keys(state: dict) -> tuple[str, str | None]:
    if any(k.startswith("vision.") or k.startswith("clip.") for k in state):
        return DEFAULT_CLIP_MODEL_ID, DEFAULT_CLIP_MODEL_ID
    return "resnet18", None


def infer_arch_clip_id_from_checkpoint(loaded: object) -> tuple[str, str | None]:
    """Returns (arch, clip_model_id) for building the right module."""
    if not isinstance(loaded, dict):
        return "resnet18", None
    arch = loaded.get("arch")
    clip_id = loaded.get("clip_model_id")
    if arch:
        arch_s = str(arch)
        if is_clip_arch(arch_s) and not clip_id:
            clip_id = DEFAULT_CLIP_MODEL_ID
        return arch_s, clip_id
    state = normalize_checkpoint_state(loaded)
    if state:
        return infer_arch_from_state_keys(state)
    return "resnet18", None


def merge_arch_metadata(
    loaded: dict | None,
    metadata_json: dict | None,
) -> tuple[str, str | None]:
    arch, clip_id = infer_arch_clip_id_from_checkpoint(loaded or {})
    if metadata_json:
        if metadata_json.get("arch"):
            arch = str(metadata_json["arch"])
        if metadata_json.get("clip_model_id"):
            clip_id = str(metadata_json["clip_model_id"])
    if is_clip_arch(arch) and not clip_id:
        clip_id = DEFAULT_CLIP_MODEL_ID
    return arch, clip_id


def build_and_load_from_train_checkpoint(loaded: dict, device: torch.device) -> nn.Module:
    """Load model weights from a dict saved by train_image_model (includes 'model' state_dict)."""
    arch, clip_id = infer_arch_clip_id_from_checkpoint(loaded)
    model = build_model(arch, clip_id, device, legacy_resnet_pretrained=False)
    state = normalize_checkpoint_state(loaded)
    load_model_weights(model, state)
    model.eval()
    return model

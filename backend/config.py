"""
Configure for your BERT model.
Adjust these to match how text_model.pt was trained.
"""
# Base BERT model used for training (e.g. bert-base-uncased, roberta-base)
BERT_BASE = "bert-base-uncased"

# Number of output classes (2 = binary: bullying / not bullying)
NUM_LABELS = 2

# Image model config (checkpoint arch overrides; legacy ResNet still supported)
IMAGE_MODEL_ARCH = "openai/clip-vit-base-patch32"
IMAGE_INPUT_SIZE = 224

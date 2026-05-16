# Image model training

Train a binary classifier (`bullying` vs `non_bullying`) with [train_image_model.py](train_image_model.py).  
Default encoder: **CLIP ViT-B/32** (`openai/clip-vit-base-patch32` via Hugging Face `transformers`). Use `--legacy-resnet` for the previous ResNet18 pipeline.  
Input layout: `split_root/train|val|test/{bullying,non_bullying}/`.

## 1) Prepare splits from your folders

### Manual dataset (recommended)

Put images in:

- `../Data/manual_dataset/bullying/`
- `../Data/manual_dataset/non_bullying/`

Then from `backend/`:

```powershell
.\prepare_manual_training.ps1
```

Use `-PrepareOnly` to only build `../Data/manual_splits/` without training. See `../Data/manual_dataset/README.txt`.

### Custom paths

```powershell
python prepare_image_dataset.py --dataset-root "..\Data\your_dataset" --output-root "..\Data\manual_splits" --seed 42 --val-ratio 0.15 --test-ratio 0.15 --copy
```

## 2) Train

```powershell
python train_image_model.py --split-root "..\Data\manual_splits" --output-dir "." --target-recall 0.85 --epochs 12 --batch-size 32

Optional: `--clip-model-id`, `--freeze-clip-backbone`, or `--legacy-resnet` for ResNet18 + ImageNet preprocessing.
```

Use a GPU when available. If too many false blocks on safe images, try `--non-bullying-loss-weight 1.2` or a lower `--target-recall`.

Outputs: `image_model.pth`, `image_model_metadata.json` (restart `server.py`).

## 3) Evaluate (optional)

`split-root` must contain **`val/`** and **`test/`** (ImageFolder). The script collects validation probabilities, scans thresholds **0.10–0.95** (step **0.01**), picks the threshold that **maximizes precision** subject to **recall ≥ 0.90** (override with `--min-recall`), prints metrics and a **top-5-by-precision** table, saves **Precision–Recall** and **Precision vs threshold** plots under `--plots-dir` (default: `eval_plots/` next to `--out-report`), then evaluates **test** at that threshold.

```powershell
python evaluate_image_model.py --split-root "..\Data\manual_splits" --model-path ".\image_model.pth" --metadata-path ".\image_model_metadata.json" --out-report ".\image_eval_report.json" --export-error-path-lists ".\error_lists"
```

Requires `scikit-learn` and `matplotlib` (see `requirements.txt`).

## Labels

Define consistent rules for what belongs in `bullying` vs `non_bullying` (harassment, hate, gore, etc.). Include hard negatives in `non_bullying` that look like real feed content you want to allow.

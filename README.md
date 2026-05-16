# Cyberbullying Shield

A real-time browser extension that detects and blocks cyberbullying content in text, image alt/title text, and images with embedded text on social media and other web pages.

## Features

- **Text detection**: Scans paragraphs, comments, posts, and other text for harmful language
- **Image detection**: Analyzes image `alt` and `title` attributes for bullying content
- **Image with text** (optional): Add Tesseract.js for OCR of text in images (see below)
- **Block & reveal**: Blocked content shows an overlay with a "Reveal Content" button if you want to view it
- **Settings**: Enable/disable text and image detection from the popup
- **Revealed list**: Content you reveal stays visible until you clear the list

## Installation

1. Open Chrome and go to `chrome://extensions/`
2. Enable **Developer mode** (toggle in top-right)
3. Click **Load unpacked**
4. Select the `cyberbullying-blocker` folder

## Supported sites

Detection runs on **all web pages**. Optimized selectors are used for:
- **Twitter / X** – tweets
- **Instagram** – comments and captions
- **YouTube** – comments
- **WhatsApp Web** – chat messages

Other sites use the generic scanner (paragraphs, list items, blockquotes, etc.).

## Usage

- The extension runs automatically on all pages
- Click the shield icon in the toolbar to open settings
- Toggle detection modes on or off
- Use "Clear revealed list" to re-block content you previously revealed
- When harmful content is detected, a dark overlay appears with a "Reveal Content" button

## Optional: OCR for images with text

To detect text embedded inside images (e.g., memes), add Tesseract.js:

1. Download `tesseract.min.js` from [Tesseract.js releases](https://github.com/naptha/tesseract.js/releases)
2. Place it in the extension root
3. Add to `manifest.json` under `web_accessible_resources`:
   ```json
   "web_accessible_resources": [{
     "resources": ["tesseract.min.js"],
     "matches": ["<all_urls>"]
   }]
   ```
4. Uncomment/restore the `loadTesseract` logic in `content.js` to load the script

## BERT backend (optional)

For more accurate detection, run the BERT model on a local backend:

1. Place `text_model.pt` in the `backend/` folder
2. Install dependencies: `pip install -r backend/requirements.txt`
3. Set env vars if needed (default: BERT_BASE=bert-base-uncased, NUM_LABELS=2)
4. Run: `python backend/server.py` or `uvicorn server:app --host 0.0.0.0 --port 8000 --app-dir backend`
5. In the extension popup, set backend URL to `http://localhost:8000`

The extension falls back to keyword detection if the backend is offline.

## Evaluate the trained image model (precision/recall/F1 + confusion)

If you trained `backend/image_model.pth`, you can evaluate it on an ImageFolder split directory:

- Expected layout:
  - `split_root/train/{bullying,non_bullying}/...`
  - `split_root/val/{bullying,non_bullying}/...`
  - `split_root/test/{bullying,non_bullying}/...`

This repo includes a ready split at `Data/hateful_memes_splits/`.

Run:

```bash
python backend/evaluate_image_model.py --split-root "Data/hateful_memes_splits" --model-path "backend/image_model.pth" --metadata-path "backend/image_model_metadata.json" --out-report "backend/eval_reports/image_eval_report.json" --min-recall 0.85
```

- Report JSON: `backend/eval_reports/image_eval_report.json`
- Plots: `backend/eval_reports/eval_plots/`

## Run the model on new text (CLI)

```bash
python backend/predict_text.py "you are worthless"
```

Or:

```bash
echo "go kill yourself" | python backend/predict_text.py --stdin
```

## Export the image model to ONNX

```bash
pip install -r backend/requirements.txt
python backend/export_image_onnx.py --model-path backend/image_model.pth --out backend/exports/image_model.onnx
```

## Detection patterns

Without the backend, the extension uses pattern-based detection. With the backend, BERT provides contextual analysis. You can extend patterns in `background.js`.

## Privacy

- Keyword mode: all processing runs locally
- BERT mode: text is sent to your local backend only (not to external servers)

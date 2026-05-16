# Detection strategy

This document explains how to improve blocking quality beyond “add more rows to the dataset,” and how the pieces of this project fit together.

## What you are optimizing

There is no single “best” model—only a tradeoff:

| Priority | What you accept | Typical lever |
|----------|-----------------|---------------|
| **Catch more harmful content (recall)** | More false blocks on benign posts | Lower server threshold, looser fusion, more context signals |
| **Fewer wrong blocks (precision)** | Some harmful posts may slip through | Higher threshold, stricter fusion, hard-negative training |

The extension exposes **Detection sensitivity** (popup): **High recall**, **Balanced**, **High precision**. That adjusts client-side fusion on top of the backend; it does not retrain the neural nets by itself.

## System overview

```mermaid
flowchart LR
  subgraph client [Extension]
    CS[content.js]
    BG[background.js]
    CS -->|text / image / context| BG
  end
  subgraph server [Backend]
    PT["/predict text"]
    PI["/predict-image"]
  end
  BG --> PT
  BG --> PI
  BG -->|rules + context score| BG
```

- **Text**: optional BERT-style classifier (`/predict`) plus **keyword/rule** hits and **nearby tweet context** fused in [background.js](background.js).
- **Images**: optional ResNet classifier on `/predict-image` when `image_model.pth` is present in `backend/`; threshold can be overridden via `image_model_metadata.json` if you add that file. The client can **veto** borderline positives when sensitivity is stricter.
- **Video**: sampled frames reuse `/predict-image` plus voting logic in [content.js](content.js).

## When more data helps

- **More data** is most useful when:
  - Errors cluster by **topic** (memes, slang, non-English) or **modality** (screenshots, heavy compression).
  - You have **hard negatives** (benign images/text that look superficially similar to positives).
- **More data alone** will not fix:
  - A **wrong objective** (threshold tuned for the wrong recall target).
  - **Train/serve skew** (e.g. training on one domain, deploying on X memes only).
  - **Fusion bugs** (client overriding server incorrectly)—fix logic before labeling thousands of rows.

Use **targeted** additions where you still maintain a dataset and training pipeline.

## Evaluation workflow (recommended)

1. **Image (offline)**  
   This repo no longer ships image dataset prep or training scripts. If you add your own `image_model.pth` (and optional `image_model_metadata.json`) under `backend/`, use your own eval workflow to tune threshold and hard negatives.

2. **Text**  
   Compare rule-only vs backend on a small hand-checked set; tune patterns in `background.js` or the backend model separately.

3. **Live (X / other sites)**  
   Use **Balanced** or **High precision** if feeds feel too noisy; use **High recall** when misses are unacceptable.

## Files to know

| File | Role |
|------|------|
| [background.js](background.js) | Rule + context scores, `fuseTextDecision` / `fuseImageDecision`, sensitivity |
| [content.js](content.js) | Scan limits, context extraction, second-pass uncertain text |
| [backend/server.py](backend/server.py) | Text inference; image inference if `image_model.pth` exists |
| `backend/image_model_metadata.json` (optional) | Image threshold / metrics when you supply this file |

## Summary

- **Dataset**: add quality and diversity where errors actually occur—not only scale.
- **Training**: for images, supply your own weights and optional metadata; keep threshold explicit if you tune offline.
- **Runtime**: use **Detection sensitivity** to align UX with recall vs precision without redeploying the server.

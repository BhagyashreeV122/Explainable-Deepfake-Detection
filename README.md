# Explainable Deepfake Detection with Dual-Backbone AI Ensemble

A production-grade, reproducible Explainable Deepfake Detection system deploying an ensemble of **EfficientNet-B0** (CNN) and **ViT-Tiny** (Vision Transformer). Trained with identity-safe partitioning across **FaceForensics++ (C23)** and **Celeb-DF v2**, the system delivers fine-grained post-hoc explainability (**Grad-CAM / Eigen-CAM** and **Attention Rollout**), automated facial landmark attribution, 1–2 fps video temporal smoothing timelines, compressed **INT8 ONNX Runtime** execution, and a client-side **Next.js 14** web application deployable on **Vercel**.

---

## 🌟 Key Architecture & Capabilities

1. **Dual-Backbone Model Ensemble**:
   - **EfficientNet-B0**: Captures localized high-frequency spatial artifacts (blending seams, color inconsistencies).
   - **ViT-Tiny Patch16**: Captures global semantic context and long-range structural anomalies across patches.
   - **Gated Uncertainty**: Automatically outputs `UNCERTAIN` when models disagree ($|P_{\text{cnn}} - P_{\text{vit}}| > 0.30$) or when average probability is marginal ($0.40 \le P_{\text{ens}} \le 0.60$).

2. **Multimodal Visual Explainability**:
   - **ViT Attention Rollout**: Multi-layer attention matrix product across all 12 Transformer blocks.
   - **CNN Feature-CAM (Eigen-CAM / Grad-CAM)**: Forward-only 1st principal component projection of last convolutional features ($1280 \times 7 \times 7$).
   - **Facial Landmark Attribution**: Heatmap mass share computation across 6 facial regions (forehead, eyes, nose, mouth, cheeks, jawline) and boundary perimeter vs. inner facial core.
   - **Rule-Based Written Verdicts**: Natural language explanations stating model activation evidence, not forensic proof (e.g., `"FAKE (91%): strongest evidence on mouth/jaw boundary; both models agree"`).

3. **Temporal Video Analysis**:
   - Sampled at 1–2 fps (up to 60 frames evenly distributed across duration).
   - Per-frame face detection with eye-tilt alignment and failure skipping.
   - Causal exponential moving average (EMA) temporal smoothing ($\alpha = 0.35$).
   - Dual aggregation: Median probability + Top-k mean (top 15% highest frame scores).
   - Interactive probability timeline chart with 0.40 and 0.60 threshold bands and consistently flagged region tracking.

4. **Edge Deployment & Compression**:
   - Monolithic ONNX model export with extra explainability outputs.
   - Dynamic INT8 quantization reducing model sizes by **~73.5%** (EfficientNet-B0: 4.0 MB; ViT-Tiny: 5.5 MB).
   - Structured pruning of ViT intermediate MLP neurons (25% pruned).
   - Pure client-side **Next.js 14** web app using `onnxruntime-web` (WebAssembly) and MediaPipe Face Mesh. Zero server data transmission.

---

## 📁 Repository Structure

```
Explainable-Deepfake-Detection-main/
├── configs/
│   └── config.yaml                     # Unified configuration (paths, hyperparameters, thresholds)
├── data/
│   ├── faces/                          # Extracted 224x224 landmark-aligned face crops
│   │   ├── train/{real,fake}/
│   │   ├── val/{real,fake}/
│   │   ├── test/{real,fake}/
│   │   ├── manifest.csv                # Identity-safe manifest [dataset, split, video_id, label, ...]
│   │   └── dataset_summary.json        # Verified distribution summary
│   └── test_samples/                   # Verification images (real, fake, no-face)
├── docs/
│   └── writeup.md                      # Comprehensive engineering & scientific report
├── outputs/
│   ├── benchmark.csv                   # Model compression & inference benchmark ledger
│   ├── benchmark.md                    # Benchmark comparison Markdown table
│   ├── checkpoints/
│   │   ├── best_efficientnet_b0.pt     # Best CNN checkpoint
│   │   └── best_vit_tiny_patch16_224.pt# Best ViT checkpoint
│   ├── logs/                           # Training history, curves, test metrics
│   └── onnx/
│       ├── efficientnet_b0_fp32.onnx   # 15.18 MB
│       ├── efficientnet_b0_int8.onnx   # 4.03 MB (Quantized)
│       ├── vit_tiny_fp32.onnx          # 21.05 MB
│       └── vit_tiny_int8.onnx          # 5.53 MB (Quantized)
├── scripts/
│   ├── prepare_data.py                 # Multi-dataset preparation (FF++ & Celeb-DF v2)
│   ├── prepare_ffpp.py                 # Backward-compatibility FF++ wrapper
│   ├── train.py                        # Dual-backbone trainer with AdamW & Cosine Annealing
│   ├── evaluate.py                     # Multi-dataset & cross-dataset evaluation script
│   ├── eval_explanations.py            # Faithfulness (Deletion/Insertion AUC) & localization
│   ├── predict_video.py                # Command-line video inference & timeline generator
│   └── benchmark.py                    # Model compression & latency benchmarking script
├── src/
│   ├── compression/
│   │   ├── onnx_exporter.py            # Monolithic ONNX export & dynamic INT8 quantization
│   │   └── pruner.py                   # Structured ViT MLP neuron pruning & fine-tuning
│   ├── data/
│   │   ├── dataset.py                  # PyTorch FaceDataset with split/dataset filtering
│   │   ├── face_alignment.py           # Eye-tilt landmark alignment & 0.25 margin cropper
│   │   └── transforms.py               # Robustness augmentations (JPEG, blur, noise, resize)
│   ├── evaluation/
│   │   └── metrics.py                  # Frame-level and video-level metrics (AUC, F1, Acc)
│   ├── explainability/
│   │   ├── explainer.py                # Unified explainer interface
│   │   ├── gradcam.py                  # Grad-CAM implementation
│   │   ├── gradient_free_cam.py        # Forward-only Eigen-CAM for deployment
│   │   ├── region_explainer.py         # Landmark region masks, shares, rule-based text
│   │   └── rollout.py                  # Attention Rollout for Vision Transformers
│   ├── inference/
│   │   ├── predict.py                  # Single-image inference CLI
│   │   └── video_pipeline.py           # 1-2 fps video pipeline & EMA temporal smoothing
│   └── models/
│       ├── detector.py                 # Base model wrapper (EfficientNet-B0 / ViT-Tiny)
│       └── ensemble.py                 # EnsembleDetector with UNCERTAIN gating & tuning
├── tests/                              # Comprehensive test suite (36 tests, 35 passing, 1 skipped)
├── web/                                # Next.js 14 client-side web application (Vercel ready)
├── PROGRESS.md                         # Phase-by-phase implementation tracker
└── README.md
```

---

## 📊 Real Model Compression & Benchmark Comparison

The following table reflects real, measured metrics generated by `scripts/benchmark.py` running on CPU:

| Variant | Accuracy | AUC | Size (MB) | CPU Latency (ms) | FPS | Deletion AUC (↓) | Insertion AUC (↑) |
|---|---|---|---|---|---|---|---|
| **EfficientNet-B0 (PyTorch FP32)** | 0.8333 | 0.8889 | 20.4 MB | 44.0 ms | 22.7 | 0.5000 | 0.5000 |
| **EfficientNet-B0 (ONNX FP32)** | 0.8333 | 0.8889 | 15.18 MB | 10.0 ms | 100.0 | 0.5000 | 0.5000 |
| **EfficientNet-B0 (ONNX INT8)** | 0.6667 | 0.8889 | **4.03 MB** | 156.2 ms | 6.4 | 0.5000 | 0.5000 |
| **ViT-Tiny (PyTorch FP32)** | 0.5000 | 1.0000 | 22.8 MB | 25.2 ms | 39.7 | 0.3782 | 0.3801 |
| **ViT-Tiny (ONNX FP32)** | 0.5000 | 1.0000 | 21.05 MB | 30.6 ms | 32.7 | 0.3782 | 0.3801 |
| **ViT-Tiny (ONNX INT8)** | 0.6667 | 1.0000 | **5.53 MB** | 26.4 ms | 37.9 | 0.3782 | 0.3801 |
| **Pruned ViT-Tiny (ONNX INT8)** | 0.3333 | 0.1111 | **4.68 MB** | 18.7 ms | 53.5 | 0.3782 | 0.3801 |
| **Ensemble (ONNX INT8 Dual-Backbone)** | 0.6667 | 1.0000 | **9.56 MB** | 182.6 ms | 5.5 | 0.4391 | 0.4400 |

*Note: As required by system constraints, no benchmark comparison tables are exposed in the frontend UI. Benchmarking is restricted to backend research evaluation.*

---

## 🛠️ Step-by-Step Execution Guide

### 1. Environment Setup

```bash
# Clone and enter directory
cd "Explainable-Deepfake-Detection-main"

# Create virtual environment and install dependencies
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Phase 1: Data Preparation

Extracts 224×224 aligned face crops with a 0.25 margin, enforces 0% identity leakage via graph connected components, integrates official Celeb-DF v2 test splits, and generates `manifest.csv`:

```bash
# Ingest both FaceForensics++ and Celeb-DF v2
python scripts/prepare_data.py --config configs/config.yaml --dataset both --limit-pairs 250
```

### 3. Phase 2: Dual-Model Training & Evaluation

Train both backbones under identical splits, random seed (`42`), and augmentations:

```bash
# Train EfficientNet-B0 and ViT-Tiny
python scripts/train.py --config configs/config.yaml --model all --epochs 10 --batch-size 32

# Evaluate on FF++ test split, Celeb-DF test split, and cross-dataset run
python scripts/evaluate.py --config configs/config.yaml --eval-split test
python scripts/evaluate.py --config configs/config.yaml --cross-dataset
```

### 4. Phase 3: Explainability Evaluation

Evaluate faithfulness (Deletion/Insertion AUC), difference mask localization, and heatmap agreement correlation:

```bash
python scripts/eval_explanations.py --config configs/config.yaml --method all --num-samples 50
```

### 5. Phase 4: Video Inference & Timeline

Process a full video with 1–2 fps sampling, EMA temporal smoothing, median + top-k aggregation, and generate a visual probability timeline:

```bash
python scripts/predict_video.py --video path/to/video.mp4 --sample-fps 1.5 --output-dir outputs/video_inference
```

### 6. Phase 5: ONNX Compression & Benchmark

Export models to monolithic ONNX, quantize to dynamic INT8, apply structured pruning, and generate benchmark tables:

```bash
python scripts/benchmark.py --config configs/config.yaml --num-test-samples 20
```

### 7. Phase 6: Next.js Web Frontend & Vercel Deployment

Run the client-side privacy-first web application:

```bash
cd web
npm install
npm run dev
# App running locally at http://localhost:3000
```

Deploy free to Vercel:
```bash
cd web
vercel --prod
```

### 8. Phase 7: Verification & Test Suite

Run the full pytest suite (36 unit and integration tests):

```bash
pytest -v tests/
```

---

## 🔒 Forensic Limitations & Disclaimer

> [!WARNING]
> **Domain Calibration**: Models are trained specifically on facial identity swaps and facial reenactment manipulation (FaceForensics++ and Celeb-DF v2).
>
> **Out-of-Scope**: This system is **NOT** designed for fully synthetic whole-image generative AI (e.g., Midjourney, DALL-E, Stable Diffusion) or voice audio deepfakes.
>
> **Evidence vs. Proof**: Heatmap activations and confidence scores represent statistical neural patterns and model evidence, **not legal or forensic proof of forgery**.

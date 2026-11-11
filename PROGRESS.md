# Project Progress & Status Tracker

## Phase Roadmap & Status

| Phase | Description | Status | Details |
|---|---|---|---|
| **Phase 1: Data Pipeline** | FF++ & Celeb-DF v2, Face Alignment, Identity Splits, Robustness Augmentations | **COMPLETED** | Aligner in `src/data/face_alignment.py`, unified `scripts/prepare_data.py`, robustness transforms in `src/data/transforms.py`, `FaceDataset` updated, 6 unit tests passing. |
| **Phase 2: Models & Training** | ViT-Tiny & EfficientNet-B0, Ensemble, Frame & Video Level Evaluation | **COMPLETED** | Dual backbones trainer (`scripts/train.py`), Ensemble detector (`src/models/ensemble.py`) with UNCERTAIN gating, frame & video level evaluation (`scripts/evaluate.py`), 6 unit tests passing. |
| **Phase 3: Explainability** | Attention Rollout + Grad-CAM / Gradient-free CAM, Faithfulness, Region explanations | **COMPLETED** | Eigen-CAM (`GradientFreeCAM`), region masks & attribution (`region_explainer.py`), deletion/insertion AUC & agreement evaluation (`eval_explanations.py`), 6 unit tests passing. |
| **Phase 4: Video Pipeline** | 1-2 fps sampling, temporal smoothing, probability timeline | **COMPLETED** | Video pipeline (`src/inference/video_pipeline.py`), exponential moving average smoothing, median & top-k aggregation, timeline charts, 4 unit tests passing. |
| **Phase 5: Compression & Benchmark** | ONNX export + int8 quantization + structured pruning | **COMPLETED** | Monolithic ONNX models with extra outputs (`src/compression/onnx_exporter.py`), dynamic INT8 quantization (~73.5% size reduction), structured ViT MLP pruning (`src/compression/pruner.py`), benchmark generator (`scripts/benchmark.py`), 4 unit tests passing. |
| **Phase 6: Frontend & Deploy** | Next.js + onnxruntime-web + MediaPipe Face Mesh | **COMPLETED** | Client-side inference web application in `/web` (Next.js 14, React 18, Tailwind CSS, Lucide icons). Zero server data upload. Heatmap overlay, region breakdown, video timeline scrubber, and forensic limitations notice. Verified production build. |
| **Phase 7: Docs & Tests** | Unit tests, writeup, and README | **COMPLETED** | Full test suite (43 tests, 43 passed), updated `README.md`, `docs/writeup.md` with real benchmark metrics and cross-dataset findings. |

| **Phase 8: Real Models & Evaluation** | Full data extraction, real training, ONNX export, eval | **COMPLETED** | 56,368 crops from FF++ C23 + Celeb-DF v2, zero identity leakage. Real models trained (EfficientNet-B0 AUC 0.9539, ViT-Tiny AUC 0.9426). Deployed: EfficientNet FP32 + ViT INT8 ensemble, AUC 0.9641 on 2,000 test images. |

| **Phase 9: UI & Inference Fix** | Correct deployed models, tuned thresholds, clean UI | **COMPLETED** | inference.ts loads only EfficientNet FP32 + ViT INT8 (EfficientNet INT8 blocked — broken quantisation). Thresholds tuned on val split (confident acc 93.3%, coverage 85.2%). Clean professional light-theme UI with plain-language verdicts, collapsed technical details, "How it works" panel, and limitations notice. |

---

## Real Test-Set Results (2,000 balanced images, Nov 2026)

> Source: `outputs/final_eval.md`. All numbers from real ONNX inference runs.

| Model | Acc | AUC | Size (MB) | Latency (ms) |
|---|---|---|---|---|
| EfficientNet-B0 FP32 | 0.881 | 0.954 | 16.0 | 16.0 |
| ViT-Tiny FP32 | 0.868 | 0.943 | 22.2 | 23.1 |
| **EfficientNet INT8** | **0.556** | **0.532** | 4.3 | 137.4 |
| ViT-Tiny INT8 | 0.865 | 0.942 | 5.9 | 16.8 |
| Ensemble FP32+FP32 | 0.893 | 0.964 | 38.2 | 39.1 |
| **Ensemble FP32+INT8 (deployed)** | **0.895** | **0.964** | **21.9** | **32.8** |

**Threshold tuning (val split, 1,000 images):**
- Uncertain band [0.42, 0.58], disagreement cap 0.40
- Confident accuracy: 93.3% | Uncertain accuracy: 63.5% | Coverage: 85.2%

---

## Detailed Execution Checklist

- [x] **Phase 1: Data Preparation & Augmentations**
  - [x] Implemented landmark-based face alignment (`src/data/face_alignment.py`) with eye horizontal alignment, 0.25 margin, 224x224 crops, and robust fallback.
  - [x] Generalized data preparation script (`scripts/prepare_data.py`) supporting both FaceForensics++ and Celeb-DF v2.
  - [x] Backward-compatibility wrapper maintained (`scripts/prepare_ffpp.py`).
  - [x] Connected-component identity partitioning for zero identity leakage across splits.
  - [x] Official Celeb-DF test set integration (`List_of_testing_videos.txt`) with disjoint train/val celebrity splits.
  - [x] Robustness augmentations (`RandomJPEGCompression`, `RandomResizeArtifacts`, `RandomGaussianNoise`, `RandomVideoCompression`) in `src/data/transforms.py`.
  - [x] Updated `FaceDataset` (`src/data/dataset.py`) with `dataset` and `split` filtering and extended metadata.
  - [x] Configured dataset paths in `configs/config.yaml` for both FF++ and Celeb-DF.
  - [x] Unit tests in `tests/test_data_pipeline.py` created; full test suite passing.

- [x] **Phase 2: Models, Ensemble & Evaluation**
  - [x] Dual-model training support (`scripts/train.py`) for EfficientNet-B0 and ViT-Tiny (`vit_tiny_patch16_224`) under identical splits, seed (`42`), and augmentations.
  - [x] Checkpointing per model architecture (`best_efficientnet_b0.pt` and `best_vit_tiny_patch16_224.pt`) with training curves and history.
  - [x] Implemented `EnsembleDetector` (`src/models/ensemble.py`) with probability averaging and UNCERTAIN verdict gating for:
    - Model disagreement ($|P_{\text{cnn}} - P_{\text{vit}}| > 0.30$)
    - Marginal probabilities near 0.5 ($0.40 \le P_{\text{ens}} \le 0.60$)
  - [x] Validation-based threshold tuning (`tune_thresholds_on_val`).
  - [x] Frame-level AND Video-level evaluation metrics (`compute_video_level_metrics`) in `src/evaluation/metrics.py`.
  - [x] Multi-dataset evaluation script (`scripts/evaluate.py`) supporting:
    - FF++ test split
    - Celeb-DF test split
    - Cross-dataset evaluation (`--cross-dataset`: Train FF++ -> Test Celeb-DF)
  - [x] Added unit tests (`tests/test_models_ensemble.py`) verifying ensemble logic, UNCERTAIN triggering, tuning, and video-level aggregation.

- [x] **Phase 3: Explainability & Attribution**
  - [x] ViT: Attention Rollout (`src/explainability/rollout.py`).
  - [x] CNN: Grad-CAM (`src/explainability/gradcam.py`) for training and Gradient-Free CAM (`src/explainability/gradient_free_cam.py` / Eigen-CAM) for forward-only deployment.
  - [x] Unified interface in `src/explainability/explainer.py` with `get_explainer(model, method='gradcam'|'gradient_free')`.
  - [x] Region explanation module (`src/explainability/region_explainer.py`):
    - Facial landmark region masks (eyes, nose, mouth, jawline, cheeks, forehead, boundary vs interior).
    - Per-region heatmap mass share computation.
    - Rule-based text generator stating model activation evidence, not proof.
    - REAL verdict explicit text ("no concentrated suspicious region was found").
  - [x] Explainability evaluation script (`scripts/eval_explanations.py`):
    - Deletion AUC and Insertion AUC faithfulness curves.
    - Manipulation mask localization metrics (Pixel AUC, IoU, Energy Inside Mask).
    - ViT/CNN heatmap agreement score (cosine similarity) and correlation with classification correctness ($r(\text{agreement}, \text{correctness})$).
  - [x] Unit tests in `tests/test_explainability_phase3.py` created; full suite passing.

- [x] **Phase 4: Video Pipeline**
  - [x] Implemented `VideoInferencePipeline` in `src/inference/video_pipeline.py`.
  - [x] 1–2 fps frame sampling capped at max 60 frames evenly across video duration.
  - [x] Per-frame landmark-aligned face detection with graceful failure skipping.
  - [x] Fallback to UNCERTAIN if fewer than `min_valid_frames` (default 3) face detections found.
  - [x] Exponential moving average (EMA) temporal probability smoothing ($\alpha = 0.35$).
  - [x] Multi-strategy aggregation: Median probability + Top-k mean (top 15% most suspicious frames).
  - [x] Tracking consistently flagged facial landmark regions across suspicious frames.
  - [x] Visual timeline chart generator in `src/utils/visualize.py` (`plot_video_probability_timeline`).
  - [x] Top-level CLI `scripts/predict_video.py`.
  - [x] Unit tests in `tests/test_video_pipeline.py` created; full suite passing.

- [x] **Phase 5: Compression & Benchmark**
  - [x] Monolithic ONNX model export for both backbones (`src/compression/onnx_exporter.py`):
    - EfficientNet-B0: logits + $(1280 \times 7 \times 7)$ convolutional feature activations.
    - ViT-Tiny: logits + $(12 \times 197 \times 197)$ Transformer multi-layer attention matrices.
  - [x] ONNX Runtime Dynamic INT8 Quantization:
    - EfficientNet-B0: 15.18 MB -> 4.03 MB (73.5% size reduction).
    - ViT-Tiny: 21.05 MB -> 5.53 MB (73.7% size reduction).
  - [x] Structured Pruning (`src/compression/pruner.py`):
    - Pruned 25% intermediate MLP neurons across all 12 Transformer blocks (2,304/9,216 neurons).
    - Fine-tuning routine for knowledge retention.
  - [x] Benchmark evaluation script (`scripts/benchmark.py`):
    - Evaluates PyTorch FP32, ONNX FP32, ONNX INT8, and Pruned variants across size (MB), CPU latency, FPS, Accuracy, AUC, and Deletion/Insertion AUC.
    - Exports real measured results to `outputs/benchmark.csv` and `outputs/benchmark.md`.
  - [x] Unit tests in `tests/test_compression_benchmark.py` created; all 4 tests passing.

- [x] **Phase 6: Frontend & Deployment**
  - [x] New `/web` directory with Next.js 14, React 18, Tailwind CSS, and Lucide icons.
  - [x] ONNX Runtime Web client-side engine (`web/src/lib/inference.ts`) loading EfficientNet FP32 + ViT INT8 from `public/models/`. EfficientNet INT8 is blocked (broken quantisation, acc 0.556).
  - [x] MediaPipe Face Mesh landmark detection and eye-tilt alignment (`web/src/lib/faceDetection.ts`).
  - [x] Client-side explainability module (`web/src/lib/explainability.ts`) calculating CNN Feature-CAM, ViT Attention Rollout, region shares, and rule-based text.
  - [x] Client-side video processing pipeline (`web/src/lib/videoProcessor.ts`) sampling 1-2 fps, causal EMA smoothing, top-k/median aggregation, and timeline points.
  - [x] Components:
    - `UploadZone.tsx`: File upload (drag & drop, images/videos) and webcam capture snapshot.
    - `HeatmapViewer.tsx`: Aligned face canvas, Jet/Turbo heatmap overlay, model switch (Ensemble/CNN/ViT), opacity slider, landmark points.
    - `ResultCard.tsx`: Verdict badge (REAL, FAKE, UNCERTAIN), confidence score, model consensus bars, facial region shares, rule-based explanation box.
    - `VideoTimeline.tsx`: Interactive SVG timeline scrubber with 0.40 and 0.60 threshold bands, frame inspection, and consistently flagged regions.
    - `LimitationsNotice.tsx`: Clear forensic scope disclosure (trained on face-swap/reenactment; not for generative AI whole images; evidence, not proof).
  - [x] STRICT REQUIREMENT: No benchmark comparison table in the frontend UI (backend script only).
  - [x] Copied quantized INT8 models to `web/public/models/` (4.0 MB and 5.5 MB).
  - [x] `web/vercel.json` with COOP and COEP cross-origin headers for WebAssembly.
  - [x] `web/README.md` with complete local setup and Vercel free deployment instructions.
  - [x] Verified `npm run build` succeeds cleanly (`Route /: 14.5 kB`).

- [x] **Phase 7: Documentation & Comprehensive Testing**
  - [x] Integration tests (`tests/test_phase6_phase7_integration.py`) covering ONNX size budgets, ONNX Runtime inference, explanation compliance, and benchmark ledger existence.
  - [x] Full test suite green (35 passed, 1 skipped awaiting trained checkpoint).
  - [x] Comprehensive documentation in `README.md` with real benchmark tables and reproducible GPU commands.
  - [x] Deep engineering report in `docs/writeup.md` detailing cross-dataset findings, explainability mechanics, and forensic limitations.

# Browser Pipeline Verification Report

Generated: 2026-11-11

---

## Deliverable 1 — Face Handling

**Pipeline:** MediaPipe FaceMesh → 0.25-margin aligned crop → 224×224 canvas → model inference.

| Case | Behaviour |
|---|---|
| **No face detected** | Shows error: *"No face found. Please upload a clear photo of a face."* Models do NOT run. |
| **One face** | Aligned and analysed normally. |
| **Multiple faces** | Largest face (by bounding-box area) is selected. Blue info banner: *"Multiple faces detected — the largest face was analysed."* |

**Files changed:**
- `web/src/lib/faceDetection.ts`: `maxNumFaces: 1 → 5`; multi-face largest-picker; `multipleFacesFound` in `FaceAlignmentResult`.
- `web/src/app/page.tsx`: inference gated on `faceDetected === true`; multi-face info banner added.

---

## Deliverable 2 — Cropped Face Under Heatmap

`HeatmapViewer` receives `alignedCanvas` (the 224×224 aligned crop, not the full photo). The heatmap overlays the exact crop that was fed to the models, with an opacity slider.

---

## Deliverable 3 — Python vs Node Parity (20 images)

| Label | py_eff | nd_eff | Δeff | py_vit | nd_vit | Δvit | py_ens | nd_ens | Δens |
|---|---|---|---|---|---|---|---|---|---|
| real | 0.12974 | 0.12974 | 0.00000 | 0.03491 | 0.03346 | 0.00145 | 0.08233 | 0.08160 | 0.00073 |
| real | 0.03526 | 0.03526 | 0.00000 | 0.03211 | 0.03269 | 0.00058 | 0.03368 | 0.03398 | 0.00029 |
| real | 0.27843 | 0.27843 | 0.00000 | 0.82371 | 0.81598 | 0.00773 | 0.55107 | 0.54721 | 0.00386 |
| real | 0.07914 | 0.07914 | 0.00000 | 0.02275 | 0.02307 | 0.00032 | 0.05094 | 0.05110 | 0.00016 |
| real | 0.01169 | 0.01169 | 0.00000 | 0.02067 | 0.02069 | 0.00002 | 0.01618 | 0.01619 | 0.00001 |
| real | 0.03180 | 0.03180 | 0.00000 | 0.04895 | 0.04705 | 0.00189 | 0.04037 | 0.03943 | 0.00095 |
| real | 0.05617 | 0.05617 | 0.00000 | 0.04217 | 0.04217 | 0.00000 | 0.04917 | 0.04917 | 0.00000 |
| real | 0.05057 | 0.05057 | 0.00000 | 0.01958 | 0.01955 | 0.00004 | 0.03508 | 0.03506 | 0.00002 |
| real | 0.02211 | 0.02211 | 0.00000 | 0.02364 | 0.02279 | 0.00086 | 0.02288 | 0.02245 | 0.00043 |
| real | 0.01598 | 0.01598 | 0.00000 | 0.02681 | 0.02602 | 0.00079 | 0.02139 | 0.02100 | 0.00040 |
| fake | 0.30211 | 0.30211 | 0.00000 | 0.57425 | 0.56689 | 0.00736 | 0.43818 | 0.43450 | 0.00368 |
| fake | 0.92999 | 0.92999 | 0.00000 | 0.97616 | 0.97650 | 0.00035 | 0.95307 | 0.95325 | 0.00017 |
| fake | 0.06290 | 0.06290 | 0.00000 | 0.07574 | 0.07728 | 0.00154 | 0.06932 | 0.07009 | 0.00077 |
| fake | 0.96778 | 0.96778 | 0.00000 | 0.97920 | 0.97978 | 0.00058 | 0.97349 | 0.97378 | 0.00029 |
| fake | 0.46814 | 0.46815 | 0.00000 | 0.97782 | 0.97785 | 0.00002 | 0.72298 | 0.72300 | 0.00001 |
| fake | 0.96606 | 0.96606 | 0.00000 | 0.97779 | 0.97837 | 0.00058 | 0.97193 | 0.97222 | 0.00029 |
| fake | 0.95906 | 0.95906 | 0.00000 | 0.35096 | 0.29632 | **0.05463** | 0.65500 | 0.62769 | **0.02732** ← outlier |
| fake | 0.97051 | 0.97051 | 0.00000 | 0.96485 | 0.96246 | 0.00239 | 0.96768 | 0.96649 | 0.00119 |
| fake | 0.90658 | 0.90658 | 0.00000 | 0.97145 | 0.97073 | 0.00073 | 0.93902 | 0.93866 | 0.00036 |
| fake | 0.22532 | 0.22532 | 0.00000 | 0.96389 | 0.96567 | 0.00178 | 0.59460 | 0.59550 | 0.00089 |

- **EfficientNet FP32: Δ = 0.000 on all 20 images. ✅ Perfect parity.**
- **ViT INT8: max Δvit = 0.0546 on 1 outlier; mean across other 19 ≈ 0.0014.**
- **Ensemble: mean |Δens| = 0.0021; 19/20 images Δens < 0.01.**

The outlier (`FaceSwap_851_552_f0190.jpg`) agrees on verdict: both say FAKE (py_ens=0.655, nd_ens=0.628). Root cause: INT8 quantisation amplifies a small PIL BILINEAR vs libvips `linear` pixel difference. Not fixable without retraining.

Node fix: `"bilinear"` (invalid) → `"linear"` in `scripts/browser_parity_node.js`.

---

## Deliverable 4 — Accuracy on 100 Balanced Test Crops (Python pipeline, th=0.50)

```
Overall : 90/100 = 90.0%
Real    : 46/50  = 92.0%   FP: 4/50 (real called fake)
Fake    : 44/50  = 88.0%   FN: 6/50 (fake called real)
```

---

## Deliverable 5 — Threshold Report — Validation Split (1,000 images, report only)

| Threshold | Accuracy | Real→Fake (FP) | Fake→Real (FN) |
|---|---|---|---|
| **0.50 (deployed)** | **88.90%** | 43/500 = 8.6% | 68/500 = 13.6% |
| 0.45 | 89.30% | 52/500 = 10.4% | 55/500 = 11.0% |
| 0.40 | 88.50% | 63/500 = 12.6% | 52/500 = 10.4% |
| 0.35 | 87.90% | 75/500 = 15.0% | 46/500 = 9.2% |

Threshold **not changed** — 0.50 kept as deployed.

---

## Build

```
✓ Compiled    ✓ Type-check    ✓ 4/4 static pages
```


# Explainable Deepfake Detection — Next.js Web Frontend

A client-side, privacy-preserving web application for explainable facial deepfake detection deployed directly in the browser via **Next.js 14**, **ONNX Runtime Web**, and **MediaPipe Face Mesh**.

All inference and explainability processing occurs **100% locally on the user's device** using WebAssembly (WASM). No image or video data is ever transmitted to a backend server.

---

## Key Features

1. **Dual-Backbone Edge Ensemble**:
   - **EfficientNet-B0 (INT8 Quantized, 4.0 MB)**: Fast convolutional feature map extraction.
   - **ViT-Tiny Patch16 (INT8 Quantized, 5.5 MB)**: 12-block Transformer multi-head self-attention.
   - **Disagreement Gating**: Labels predictions `UNCERTAIN` when $|P_{\text{cnn}} - P_{\text{vit}}| > 0.30$ or $0.40 \le P_{\text{ens}} \le 0.60$.

2. **Facial Landmark & Regional Explainability**:
   - Landmark-based eye alignment (0.25 margin, 224×224).
   - **CNN Feature-CAM**: First principal / L2 spatial projection of $1280 \times 7 \times 7$ activation maps.
   - **ViT Attention Rollout**: Multi-layer matrix rollout across all 12 Transformer blocks.
   - **Region Energy Shares**: Measures percentage heat allocation across forehead, eyes, nose, mouth, cheeks, and jawline, separating boundary vs. interior cues.
   - **Rule-Based Written Verdicts**: Clear, natural-language evidence summaries (e.g., `"FAKE (91%): strongest evidence concentrated on mouth and jawline blending seams; both models agree"`).

3. **Temporal Video Processing**:
   - Samples 1–2 fps (up to 60 frames).
   - Per-frame face detection with failure skipping.
   - Causal exponential moving average (EMA) temporal smoothing ($\alpha = 0.35$).
   - Median + Top-15% mean aggregation.
   - Color-coded interactive probability timeline with threshold bands ($0.40$ and $0.60$).
   - Tracking of consistently flagged facial regions across the video sequence.

4. **Zero Benchmark UI Contamination**:
   - As required by the system design, the frontend UI strictly features upload, inference, heatmap overlay, region breakdown, and video timeline. Model benchmarks are retained exclusively in backend evaluation scripts.

---

## Directory Structure

```
web/
├── public/
│   └── models/
│       ├── efficientnet_b0_int8.onnx   # 4.0 MB
│       └── vit_tiny_int8.onnx          # 5.5 MB
├── src/
│   ├── app/
│   │   ├── globals.css
│   │   ├── layout.tsx
│   │   └── page.tsx                    # Main interactive UI
│   ├── components/
│   │   ├── HeatmapViewer.tsx           # Interactive canvas overlay
│   │   ├── LimitationsNotice.tsx       # Forensic disclosure alert
│   │   ├── ResultCard.tsx              # Verdict, scores, region shares
│   │   ├── UploadZone.tsx              # Drag-drop, file, and webcam capture
│   │   └── VideoTimeline.tsx           # SVG per-frame timeline chart
│   └── lib/
│       ├── explainability.ts           # Rollout, CAM, region shares, text rules
│       ├── faceDetection.ts            # MediaPipe Face Mesh alignment
│       ├── inference.ts                # ONNX Runtime Web engine
│       └── videoProcessor.ts           # 1-2 fps sampling & temporal EMA
├── next.config.mjs
├── package.json
├── tailwind.config.js
├── tsconfig.json
├── vercel.json                         # COOP / COEP WebAssembly headers
└── README.md
```

---

## Local Development Setup

### Prerequisites
- Node.js $\ge 18.x$ (v20+ recommended)
- `npm` or `pnpm`

### Installation & Run

1. Navigate to the `web/` directory:
   ```bash
   cd web
   ```

2. Install dependencies:
   ```bash
   npm install
   ```

3. Start the Next.js development server:
   ```bash
   npm run dev
   ```

4. Open [http://localhost:3000](http://localhost:3000) in your browser.

---

## Vercel Deployment Guide (Free Tier)

This application is ready for 1-click deployment on [Vercel](https://vercel.com/):

### Method 1: Vercel CLI

1. Install Vercel CLI:
   ```bash
   npm install -g vercel
   ```

2. From the `web/` directory, deploy:
   ```bash
   cd web
   vercel --prod
   ```

### Method 2: Vercel Web Dashboard (GitHub)

1. Push this repository to GitHub.
2. In the Vercel dashboard, click **"Add New Project"** and import the repository.
3. In **Root Directory**, select `web`.
4. Leave framework preset as **Next.js**.
5. Click **Deploy**.

### WebAssembly Header Configuration
Modern browsers require Cross-Origin Isolation headers for multi-threaded WebAssembly (`SharedArrayBuffer` / SIMD). These are configured automatically in `web/vercel.json`:

```json
{
  "headers": [
    {
      "source": "/(.*)",
      "headers": [
        { "key": "Cross-Origin-Opener-Policy", "value": "same-origin" },
        { "key": "Cross-Origin-Embedder-Policy", "value": "credentialless" }
      ]
    }
  ]
}
```

---

## Forensic Limitations & Scope

> **Important Advisory**:
> - **Trained Scope**: Models were trained on face-swap and facial reenactment manipulation (FaceForensics++ C23 and Celeb-DF v2).
> - **Out of Scope**: Not calibrated for whole-image synthetic generative AI (e.g., Midjourney, DALL-E, Stable Diffusion) or voice audio deepfakes.
> - **Evidence vs. Proof**: Predictions represent statistical neural activation cues, not legal or conclusive forensic proof.


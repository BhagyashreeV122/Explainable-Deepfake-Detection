/**
 * Client-Side Explainability & Region Analysis Module.
 * Computes Grad-CAM/Eigen-CAM for CNN, Attention Rollout for ViT,
 * Facial Region Shares, and Rule-Based Explanation Text.
 */

export interface ExplanationMetrics {
  cnnHeatmap: Float32Array;      // 224 * 224 normalized [0, 1]
  vitHeatmap: Float32Array;      // 224 * 224 normalized [0, 1]
  ensembleHeatmap: Float32Array; // 224 * 224 normalized [0, 1]
  regionShares: Record<string, number>; // percentages summing to 100%
  boundaryShare: number;         // percentage [0, 100]
  interiorShare: number;         // percentage [0, 100]
  topRegion: string;
  explanationText: string;
}

/**
 * Bilinearly interpolate a small HxW grid into 224x224.
 */
function interpolateTo224(grid: Float32Array, h: number, w: number): Float32Array {
  const out = new Float32Array(224 * 224);
  const scaleY = (h - 1) / 223.0;
  const scaleX = (w - 1) / 223.0;

  for (let y = 0; y < 224; y++) {
    const srcY = y * scaleY;
    const y0 = Math.floor(srcY);
    const y1 = Math.min(h - 1, y0 + 1);
    const dy = srcY - y0;

    for (let x = 0; x < 224; x++) {
      const srcX = x * scaleX;
      const x0 = Math.floor(srcX);
      const x1 = Math.min(w - 1, x0 + 1);
      const dx = srcX - x0;

      const v00 = grid[y0 * w + x0];
      const v01 = grid[y0 * w + x1];
      const v10 = grid[y1 * w + x0];
      const v11 = grid[y1 * w + x1];

      const val =
        (1 - dy) * ((1 - dx) * v00 + dx * v01) +
        dy * ((1 - dx) * v10 + dx * v11);
      out[y * 224 + x] = val;
    }
  }
  return out;
}

/**
 * Normalize array to [0, 1].
 */
function minMaxNormalize(arr: Float32Array): Float32Array {
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < arr.length; i++) {
    if (arr[i] < min) min = arr[i];
    if (arr[i] > max) max = arr[i];
  }
  const range = max - min || 1.0;
  const out = new Float32Array(arr.length);
  for (let i = 0; i < arr.length; i++) {
    out[i] = (arr[i] - min) / range;
  }
  return out;
}

/**
 * Compute CNN Feature Map Activation (Eigen-CAM / L2 projection of 1280x7x7).
 */
export function computeCnnActivation(featMap: Float32Array | null): Float32Array {
  if (!featMap || featMap.length < 1280 * 7 * 7) {
    // Return diffuse center gaussian if feature map unavailable
    return createCenterDiffuseMap();
  }

  const channels = 1280;
  const h = 7;
  const w = 7;
  const spatialSize = h * w;
  const grid7 = new Float32Array(spatialSize);

  // Compute channel L2 norm at each spatial location
  for (let pos = 0; pos < spatialSize; pos++) {
    let sumSq = 0;
    for (let c = 0; c < channels; c++) {
      const val = featMap[c * spatialSize + pos];
      sumSq += val * val;
    }
    grid7[pos] = Math.sqrt(sumSq);
  }

  const upsampled = interpolateTo224(grid7, h, w);
  return minMaxNormalize(upsampled);
}

/**
 * Compute ViT Attention Rollout from (12, 197, 197) attention matrices.
 */
export function computeVitRollout(attentions: Float32Array | null): Float32Array {
  if (!attentions || attentions.length < 12 * 197 * 197) {
    return createCenterDiffuseMap();
  }

  const numTokens = 197;
  const tokenSq = numTokens * numTokens;
  const numLayers = 12;

  // Initialize rollout with Identity
  let rollout = new Float32Array(tokenSq);
  for (let i = 0; i < numTokens; i++) {
    rollout[i * numTokens + i] = 1.0;
  }

  for (let l = 0; l < numLayers; l++) {
    const layerOffset = l * tokenSq;
    const aLayer = new Float32Array(tokenSq);

    // Add identity and average: A_bar = 0.5 * A + 0.5 * I
    for (let r = 0; r < numTokens; r++) {
      let rowSum = 0;
      for (let c = 0; c < numTokens; c++) {
        let val = 0.5 * attentions[layerOffset + r * numTokens + c];
        if (r === c) val += 0.5;
        aLayer[r * numTokens + c] = val;
        rowSum += val;
      }
      if (rowSum > 0) {
        for (let c = 0; c < numTokens; c++) {
          aLayer[r * numTokens + c] /= rowSum;
        }
      }
    }

    // Multiply: nextRollout = aLayer * rollout
    const nextRollout = new Float32Array(tokenSq);
    for (let r = 0; r < numTokens; r++) {
      for (let k = 0; k < numTokens; k++) {
        const aVal = aLayer[r * numTokens + k];
        if (aVal === 0) continue;
        for (let c = 0; c < numTokens; c++) {
          nextRollout[r * numTokens + c] += aVal * rollout[k * numTokens + c];
        }
      }
    }
    rollout = nextRollout;
  }

  // Extract CLS token attention to patch tokens (indices 1..196)
  const patchGrid = new Float32Array(14 * 14);
  for (let i = 1; i < numTokens; i++) {
    patchGrid[i - 1] = rollout[0 * numTokens + i];
  }

  const upsampled = interpolateTo224(patchGrid, 14, 14);
  return minMaxNormalize(upsampled);
}

function createCenterDiffuseMap(): Float32Array {
  const map = new Float32Array(224 * 224);
  for (let y = 0; y < 224; y++) {
    for (let x = 0; x < 224; x++) {
      const dx = (x - 112) / 60;
      const dy = (y - 112) / 60;
      map[y * 224 + x] = Math.exp(-(dx * dx + dy * dy) / 2.0);
    }
  }
  return minMaxNormalize(map);
}

/**
 * Generate full explanation metrics, region breakdown, and plain-language explanation text.
 * Text uses no technical terms (no CAM, rollout, ONNX, INT8, landmarks, activations).
 */
export function generateExplanation(
  p_eff: number,
  p_vit: number,
  p_ens: number,
  verdict: "REAL" | "FAKE",
  effFeatMap: Float32Array | null,
  vitAttns: Float32Array | null,
  regionMasks: Record<string, Uint8Array>
): ExplanationMetrics {
  const cnnHeatmap = computeCnnActivation(effFeatMap);
  const vitHeatmap = computeVitRollout(vitAttns);

  // Ensemble heatmap: average
  const ensembleHeatmap = new Float32Array(224 * 224);
  for (let i = 0; i < 224 * 224; i++) {
    ensembleHeatmap[i] = 0.5 * cnnHeatmap[i] + 0.5 * vitHeatmap[i];
  }

  // Region breakdown
  const targetRegions = ["forehead", "eyes", "nose", "mouth", "cheeks", "jawline"];
  const rawEnergies: Record<string, number> = {};
  let totalLandmarkEnergy = 0.0001;

  for (const reg of targetRegions) {
    const mask = regionMasks[reg];
    let energy = 0;
    if (mask) {
      for (let i = 0; i < 224 * 224; i++) {
        if (mask[i] === 1) energy += ensembleHeatmap[i];
      }
    }
    rawEnergies[reg] = energy;
    totalLandmarkEnergy += energy;
  }

  const regionShares: Record<string, number> = {};
  let topRegion = "mouth";
  let maxShare = -1;

  for (const reg of targetRegions) {
    const share = Math.round((rawEnergies[reg] / totalLandmarkEnergy) * 1000) / 10.0;
    regionShares[reg] = share;
    if (share > maxShare) {
      maxShare = share;
      topRegion = reg;
    }
  }

  // Boundary vs Interior
  let bEnergy = 0;
  let inEnergy = 0;
  const bMask = regionMasks.boundary;
  const inMask = regionMasks.interior;
  for (let i = 0; i < 224 * 224; i++) {
    if (bMask && bMask[i] === 1) bEnergy += ensembleHeatmap[i];
    if (inMask && inMask[i] === 1) inEnergy += ensembleHeatmap[i];
  }
  const totBI = bEnergy + inEnergy || 1.0;
  const boundaryShare = Math.round((bEnergy / totBI) * 1000) / 10.0;
  const interiorShare = Math.round((inEnergy / totBI) * 1000) / 10.0;

  // ── Plain-language explanation text ─────────────────────────────────────────
  // Rules:
  //   • Name a facial region only when its share clearly dominates (> 35%).
  //   • No technical terms: no CAM, rollout, ONNX, INT8, landmarks, activations.
  //   • Never claim anything the numbers do not support.
  const shareValues = targetRegions.map((r) => regionShares[r] || 0);
  const maxShareVal = Math.max(...shareValues);
  const minShareVal = Math.min(...shareValues);
  const isUniform = (maxShareVal - minShareVal) < 8.0 || maxShareVal < 22.0;

  const dominantRegion =
    !isUniform && maxShare > 35
      ? topRegion  // e.g. "eyes", "mouth", "jawline"
      : null;

  let explanationText: string;
  if (verdict === "FAKE") {
    if (dominantRegion) {
      explanationText = `This image shows signs of manipulation. The system noticed unnatural patterns, mostly around the ${dominantRegion}.`;
    } else {
      explanationText = `This image shows signs of manipulation. The system noticed unnatural patterns spread across the face.`;
    }
  } else {
    // REAL
    explanationText = `No clear signs of manipulation were found. The face texture and edges look natural.`;
  }

  return {
    cnnHeatmap,
    vitHeatmap,
    ensembleHeatmap,
    regionShares,
    boundaryShare,
    interiorShare,
    topRegion,
    explanationText,
  };
}

/**
 * Render heatmap overlay on a 224x224 canvas with Jet/Turbo colormap.
 */
export function renderHeatmapOverlay(
  canvas: HTMLCanvasElement,
  heatmap: Float32Array,
  opacity: number
): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const imgData = ctx.createImageData(224, 224);
  const data = imgData.data;

  for (let i = 0; i < 224 * 224; i++) {
    const val = Math.max(0, Math.min(1, heatmap[i]));
    // Turbo/Jet color map approximation
    let r = 0, g = 0, b = 0;
    if (val < 0.25) {
      r = 0;
      g = Math.round(4 * val * 255);
      b = 255;
    } else if (val < 0.5) {
      r = 0;
      g = 255;
      b = Math.round((1 - 4 * (val - 0.25)) * 255);
    } else if (val < 0.75) {
      r = Math.round(4 * (val - 0.5) * 255);
      g = 255;
      b = 0;
    } else {
      r = 255;
      g = Math.round((1 - 4 * (val - 0.75)) * 255);
      b = 0;
    }

    const alpha = Math.round(val * opacity * 255);
    data[i * 4] = r;
    data[i * 4 + 1] = g;
    data[i * 4 + 2] = b;
    data[i * 4 + 3] = alpha;
  }

  ctx.putImageData(imgData, 0, 0);
}


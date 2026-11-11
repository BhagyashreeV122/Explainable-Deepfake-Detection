/**
 * Client-Side Video Processing Pipeline.
 * Samples video at 1-2 fps (max 60 frames), aligns faces, runs inference,
 * applies causal EMA smoothing, top-k/median aggregation, and generates timeline.
 */

import { detectAndAlignFace } from "./faceDetection";
import { runEnsembleInference } from "./inference";
import { generateExplanation, ExplanationMetrics } from "./explainability";

export interface FrameResult {
  timestampSec: number;
  frameIdx: number;
  rawProb: number;
  smoothedProb: number;
  p_eff: number;
  p_vit: number;
  topRegion: string;
  verdict: "REAL" | "FAKE";
  explanationMetrics: ExplanationMetrics;
  thumbnailUrl: string;
}

export interface VideoAnalysisResult {
  verdict: "REAL" | "FAKE";
  aggregatedProb: number;
  medianProb: number;
  topkMeanProb: number;
  totalSampledFrames: number;
  validFaceFrames: number;
  fakeFrameCount: number;   // number of frames with rawProb >= 0.5
  timeline: FrameResult[];
  consistentlyFlaggedRegions: Array<{ region: string; frequency: number }>;
  summaryExplanation: string;
}

/**
 * Apply causal Exponential Moving Average (EMA) smoothing to probabilities.
 */
function applyEmaSmoothing(rawProbs: number[], alpha: number = 0.35): number[] {
  if (rawProbs.length === 0) return [];
  const smoothed: number[] = [rawProbs[0]];
  for (let i = 1; i < rawProbs.length; i++) {
    const s = alpha * rawProbs[i] + (1 - alpha) * smoothed[i - 1];
    smoothed.push(Math.round(s * 1000) / 1000);
  }
  return smoothed;
}

/**
 * Process video file in browser.
 */
export async function processVideoFile(
  videoFile: File,
  onProgress?: (progress: { current: number; total: number; message: string }) => void
): Promise<VideoAnalysisResult> {
  return new Promise((resolve, reject) => {
    const video = document.createElement("video");
    video.src = URL.createObjectURL(videoFile);
    video.crossOrigin = "anonymous";
    video.muted = true;
    video.playsInline = true;

    video.onloadedmetadata = async () => {
      try {
        const duration = video.duration || 10;
        const fpsSampleRate = 1.5; // 1.5 frames per second
        const stepSec = 1.0 / fpsSampleRate;
        const maxFrames = 60;

        const timestamps: number[] = [];
        for (let t = 0.5; t < duration && timestamps.length < maxFrames; t += stepSec) {
          timestamps.push(t);
        }

        const totalFrames = timestamps.length;
        const validFrames: FrameResult[] = [];
        const regionCounts: Record<string, number> = {};

        const canvas = document.createElement("canvas");
        canvas.width = video.videoWidth || 640;
        canvas.height = video.videoHeight || 480;
        const ctx = canvas.getContext("2d");

        for (let i = 0; i < totalFrames; i++) {
          const t = timestamps[i];
          onProgress?.({
            current: i + 1,
            total: totalFrames,
            message: `Analyzing frame ${i + 1}/${totalFrames} (t = ${t.toFixed(1)}s)...`,
          });

          // Seek video to timestamp
          await new Promise<void>((res) => {
            const onSeeked = () => {
              video.removeEventListener("seeked", onSeeked);
              res();
            };
            video.addEventListener("seeked", onSeeked);
            video.currentTime = t;
          });

          if (ctx) {
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
          }

          // Face alignment
          const alignRes = await detectAndAlignFace(canvas);
          if (!alignRes.faceDetected) {
            continue; // Skip frame without detected face
          }

          // Dual-backbone inference
          const inferRes = await runEnsembleInference(alignRes.alignedCanvas);
          const expRes = generateExplanation(
            inferRes.p_eff,
            inferRes.p_vit,
            inferRes.p_ens,
            inferRes.verdict,
            inferRes.eff_feature_map,
            inferRes.vit_attentions,
            alignRes.regionMasks
          );

          // Track flagged regions if fake or suspicious
          if (inferRes.p_ens > 0.45) {
            regionCounts[expRes.topRegion] = (regionCounts[expRes.topRegion] || 0) + 1;
          }

          validFrames.push({
            timestampSec: t,
            frameIdx: i,
            rawProb: inferRes.p_ens,
            smoothedProb: inferRes.p_ens, // will be updated below
            p_eff: inferRes.p_eff,
            p_vit: inferRes.p_vit,
            topRegion: expRes.topRegion,
            verdict: inferRes.verdict,
            explanationMetrics: expRes,
            thumbnailUrl: alignRes.alignedCanvas.toDataURL("image/jpeg", 0.7),
          });
        }

        URL.revokeObjectURL(video.src);

        // Fail-safe if too few valid frames
        if (validFrames.length < 3) {
          resolve({
            verdict: "REAL",
            aggregatedProb: 0.5,
            medianProb: 0.5,
            topkMeanProb: 0.5,
            totalSampledFrames: totalFrames,
            validFaceFrames: validFrames.length,
            fakeFrameCount: 0,
            timeline: validFrames,
            consistentlyFlaggedRegions: [],
            summaryExplanation:
              "Too few clear facial frames were found in this video to make a determination.",
          });
          return;
        }

        // Apply EMA smoothing
        const rawProbs = validFrames.map((f) => f.rawProb);
        const smoothed = applyEmaSmoothing(rawProbs);
        for (let i = 0; i < validFrames.length; i++) {
          validFrames[i].smoothedProb = smoothed[i];
        }

        // Calculate median
        const sortedProbs = [...smoothed].sort((a, b) => a - b);
        const mid = Math.floor(sortedProbs.length / 2);
        const medianProb =
          sortedProbs.length % 2 !== 0
            ? sortedProbs[mid]
            : (sortedProbs[mid - 1] + sortedProbs[mid]) / 2.0;

        // Calculate top-k mean (top 15% highest frames)
        const k = Math.max(1, Math.ceil(sortedProbs.length * 0.15));
        const topKValues = sortedProbs.slice(sortedProbs.length - k);
        const topkMeanProb = topKValues.reduce((a, b) => a + b, 0) / k;

        // Blended video probability
        const aggregatedProb = Math.round((0.5 * medianProb + 0.5 * topkMeanProb) * 1000) / 1000;

        // Consistently flagged regions (present in >= 20% of valid frames)
        const consistentlyFlaggedRegions: Array<{ region: string; frequency: number }> = [];
        for (const [reg, count] of Object.entries(regionCounts)) {
          const freq = Math.round((count / validFrames.length) * 100);
          if (freq >= 20) {
            consistentlyFlaggedRegions.push({ region: reg, frequency: freq });
          }
        }
        consistentlyFlaggedRegions.sort((a, b) => b.frequency - a.frequency);

        // Determine final video verdict: simple >= 0.5 threshold
        const verdict: "REAL" | "FAKE" = aggregatedProb >= 0.5 ? "FAKE" : "REAL";
        const fakeFrameCount = validFrames.filter((f) => f.rawProb >= 0.5).length;

        const topRegionsStr =
          consistentlyFlaggedRegions.length > 0
            ? consistentlyFlaggedRegions[0].region
            : null;

        // Plain-language summary (used for video result card explanation)
        const summaryExplanation =
          verdict === "FAKE"
            ? topRegionsStr
              ? `This video shows signs of manipulation. The system noticed unnatural patterns, mostly around the ${topRegionsStr}.`
              : `This video shows signs of manipulation. The system noticed unnatural patterns spread across the face.`
            : `No clear signs of manipulation were found across the analysed frames. The face looks natural.`;

        resolve({
          verdict,
          aggregatedProb,
          medianProb,
          topkMeanProb,
          totalSampledFrames: totalFrames,
          validFaceFrames: validFrames.length,
          fakeFrameCount,
          timeline: validFrames,
          consistentlyFlaggedRegions,
          summaryExplanation,
        });
      } catch (err) {
        reject(err);
      }
    };

    video.onerror = (err) => reject(new Error("Failed to load video: " + err));
  });
}


"use client";

import React, { useState } from "react";
import { ShieldCheck, ChevronDown, RefreshCcw, AlertTriangle, Cpu, Brain } from "lucide-react";
import { UploadZone } from "../components/UploadZone";
import { HeatmapViewer } from "../components/HeatmapViewer";
import { VideoTimeline } from "../components/VideoTimeline";

import { detectAndAlignFace, FaceAlignmentResult } from "../lib/faceDetection";
import { runEnsembleInference, InferenceResult } from "../lib/inference";
import { generateExplanation, ExplanationMetrics } from "../lib/explainability";
import { processVideoFile, VideoAnalysisResult, FrameResult } from "../lib/videoProcessor";

// ─── Helpers ─────────────────────────────────────────────────────────────────

function verdictLabel(v: "REAL" | "FAKE"): string {
  return v === "FAKE" ? "Fake" : "Real";
}

function verdictBannerClass(v: "REAL" | "FAKE"): string {
  return v === "FAKE"
    ? "bg-red-50 border-red-200 text-red-900"
    : "bg-emerald-50 border-emerald-200 text-emerald-900";
}

function verdictDot(v: "REAL" | "FAKE"): string {
  return v === "FAKE" ? "bg-red-500" : "bg-emerald-500";
}

function probMeterColor(v: "REAL" | "FAKE"): string {
  return v === "FAKE" ? "bg-red-500" : "bg-emerald-500";
}

/** Confidence %: how sure the model is about the predicted class. */
function confidencePct(verdict: "REAL" | "FAKE", p_ens: number): number {
  return verdict === "FAKE"
    ? Math.round(p_ens * 100)
    : Math.round((1 - p_ens) * 100);
}

// ─── Main Page ───────────────────────────────────────────────────────────────

export default function Home() {
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [statusMessage, setStatusMessage] = useState<string>("");
  const [errorMessage, setErrorMessage] = useState<string>("");

  const [alignmentResult, setAlignmentResult] = useState<FaceAlignmentResult | null>(null);
  const [inferenceResult, setInferenceResult] = useState<InferenceResult | null>(null);
  const [explanation, setExplanation] = useState<ExplanationMetrics | null>(null);
  const [videoAnalysis, setVideoAnalysis] = useState<VideoAnalysisResult | null>(null);

  const resetState = () => {
    setAlignmentResult(null);
    setInferenceResult(null);
    setExplanation(null);
    setVideoAnalysis(null);
    setStatusMessage("");
    setErrorMessage("");
  };

  const handleImageSelected = async (img: HTMLImageElement) => {
    resetState();
    setIsLoading(true);
    try {
      setStatusMessage("Detecting face…");
      const alignRes = await detectAndAlignFace(img);

      if (!alignRes.faceDetected) {
        setErrorMessage("No face found. Please upload a clear photo of a face.");
        setIsLoading(false);
        return;
      }

      setAlignmentResult(alignRes);

      if (alignRes.multipleFacesFound) {
        setStatusMessage("Multiple faces found — analysing the largest.");
        await new Promise<void>((r) => setTimeout(r, 800));
      }

      setStatusMessage("Running analysis…");
      const inferRes = await runEnsembleInference(alignRes.alignedCanvas, (msg) =>
        setStatusMessage(msg)
      );
      setInferenceResult(inferRes);

      setStatusMessage("Computing heatmap…");
      const expRes = generateExplanation(
        inferRes.p_eff,
        inferRes.p_vit,
        inferRes.p_ens,
        inferRes.verdict,
        inferRes.eff_feature_map,
        inferRes.vit_attentions,
        alignRes.regionMasks
      );
      setExplanation(expRes);
    } catch (err: any) {
      setErrorMessage(err?.message || String(err));
    } finally {
      setIsLoading(false);
      setStatusMessage("");
    }
  };

  const handleVideoSelected = async (file: File) => {
    resetState();
    setIsLoading(true);
    try {
      setStatusMessage("Initialising video processor…");
      const res = await processVideoFile(file, ({ message }) => setStatusMessage(message));
      setVideoAnalysis(res);
      if (res.timeline.length > 0) {
        const first = res.timeline[0];
        setInferenceResult({
          p_eff: first.p_eff,
          p_vit: first.p_vit,
          p_ens: first.rawProb,
          verdict: first.verdict,
          eff_feature_map: null,
          vit_attentions: null,
          raw_eff_logits: [],
          raw_vit_logits: [],
        });
        setExplanation(first.explanationMetrics);
      }
    } catch (err: any) {
      setErrorMessage(err?.message || String(err));
    } finally {
      setIsLoading(false);
      setStatusMessage("");
    }
  };

  const handleSelectTimelineFrame = (frame: FrameResult) => {
    setInferenceResult({
      p_eff: frame.p_eff,
      p_vit: frame.p_vit,
      p_ens: frame.rawProb,
      verdict: frame.verdict,
      eff_feature_map: null,
      vit_attentions: null,
      raw_eff_logits: [],
      raw_vit_logits: [],
    });
    setExplanation(frame.explanationMetrics);
  };

  const verdict = inferenceResult?.verdict ?? null;
  const pEns = inferenceResult?.p_ens ?? 0;
  const confPct = verdict ? confidencePct(verdict, pEns) : 0;
  const hasResult = !!(inferenceResult || videoAnalysis);

  // Frame count for video
  const fakeFrameCount = videoAnalysis?.fakeFrameCount ?? null;
  const totalCheckedFrames = videoAnalysis?.validFaceFrames ?? null;

  // Multi-face note (shown when alignment result says multiple faces were found)
  const multipleFacesNote = alignmentResult?.multipleFacesFound ?? false;

  return (
    <div className="min-h-screen bg-[#f8fafc] text-slate-900">
      {/* ── Header ── */}
      <header className="border-b border-slate-200 bg-white/80 backdrop-blur-sm sticky top-0 z-10">
        <div className="max-w-3xl mx-auto px-4 py-3 flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <ShieldCheck className="h-5 w-5 text-blue-600 shrink-0" />
            <h1 className="text-sm font-bold text-slate-900 leading-tight">
              Deepfake Detector
            </h1>
          </div>
          {hasResult && (
            <button
              onClick={resetState}
              className="flex items-center gap-1.5 text-xs text-slate-500 hover:text-slate-800 border border-slate-200 hover:border-slate-400 px-2.5 py-1.5 rounded-lg"
            >
              <RefreshCcw className="h-3.5 w-3.5" /> Analyse another
            </button>
          )}
        </div>
      </header>

      <main className="max-w-3xl mx-auto px-4 py-8 space-y-6">

        {/* ── Upload Zone ── */}
        <section>
          <UploadZone
            onImageSelected={handleImageSelected}
            onVideoSelected={handleVideoSelected}
            isLoading={isLoading}
            statusMessage={statusMessage}
          />
        </section>

        {/* ── Error Banner ── */}
        {errorMessage && (
          <div className="bg-red-50 border border-red-200 text-red-700 rounded-xl p-4 text-sm flex items-start gap-2">
            <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5 text-red-500" />
            <span>{errorMessage}</span>
          </div>
        )}

        {/* ── Multi-face info note ── */}
        {multipleFacesNote && !errorMessage && (
          <div className="bg-blue-50 border border-blue-200 text-blue-800 rounded-xl p-3 text-sm">
            Multiple faces detected — the largest face was analysed.
          </div>
        )}

        {/* ── Video Timeline ── */}
        {videoAnalysis && videoAnalysis.timeline.length > 0 && (
          <section>
            <VideoTimeline
              analysis={videoAnalysis}
              onSelectFrame={handleSelectTimelineFrame}
            />
          </section>
        )}

        {/* ── Result Card ── */}
        {inferenceResult && verdict && (
          <section className="bg-white border border-slate-200 rounded-2xl shadow-sm overflow-hidden">

            {/* Verdict banner */}
            <div className={`p-5 border-b ${verdictBannerClass(verdict)}`}>
              <div className="flex items-center justify-between gap-4">
                <div className="flex items-center gap-3">
                  <span className={`inline-block w-3 h-3 rounded-full shrink-0 ${verdictDot(verdict)}`} />
                  <div>
                    <p className="text-xs font-semibold uppercase tracking-widest opacity-60 mb-0.5">
                      {verdict === "FAKE" ? "Manipulated" : "No manipulation detected"}
                    </p>
                    <h2 className="text-2xl font-extrabold leading-tight">
                      {verdictLabel(verdict)}
                    </h2>
                  </div>
                </div>

                {/* Confidence */}
                <div className="text-right shrink-0">
                  <p className="text-3xl font-extrabold font-mono">{confPct}%</p>
                  <p className="text-[11px] opacity-50 mt-0.5">confidence</p>
                </div>
              </div>

              {/* Thin bar */}
              <div className="mt-4 h-2 bg-black/10 rounded-full overflow-hidden">
                <div
                  className={`h-full rounded-full transition-all duration-700 ${probMeterColor(verdict)}`}
                  style={{ width: `${confPct}%` }}
                />
              </div>
            </div>

            {/* Heatmap + Explanation */}
            <div className="px-5 py-5 border-b border-slate-100">
              <div className="flex flex-col sm:flex-row gap-5 items-start">
                {/* Heatmap — only show when we have an aligned face */}
                {alignmentResult && (
                  <div className="shrink-0">
                    <p className="text-[11px] font-semibold text-slate-400 uppercase tracking-wide mb-2">
                      Where the system focused
                    </p>
                    <HeatmapViewer
                      alignedCanvas={alignmentResult.alignedCanvas}
                      cnnHeatmap={explanation?.cnnHeatmap ?? null}
                      vitHeatmap={explanation?.vitHeatmap ?? null}
                      ensembleHeatmap={explanation?.ensembleHeatmap ?? null}
                      landmarks={alignmentResult.landmarks224}
                    />
                  </div>
                )}

                {/* Explanation text */}
                <div className="flex-1 space-y-3 pt-1">
                  {explanation && (
                    <p className="text-sm text-slate-700 leading-relaxed">
                      {videoAnalysis
                        ? videoAnalysis.summaryExplanation
                        : explanation.explanationText}
                    </p>
                  )}

                  {/* Video frame count line */}
                  {fakeFrameCount !== null && totalCheckedFrames !== null && (
                    <p className="text-sm text-slate-700">
                      {fakeFrameCount} of {totalCheckedFrames} checked frames showed signs of manipulation.
                    </p>
                  )}

                  {/* Disclaimer */}
                  <p className="text-xs text-slate-400">
                    This is an automated estimate, not proof.
                  </p>

                  {/* ── Cyber Help Box — FAKE only ── */}
                  {verdict === "FAKE" && (
                    <div className="mt-3 border border-red-200 bg-red-50 rounded-xl p-4 space-y-2.5">
                      <p className="text-sm font-semibold text-red-800">
                        If this is being used to harm you
                      </p>
                      <ul className="space-y-1.5 text-sm text-red-900">
                        <li className="flex items-start gap-2">
                          <span className="mt-0.5 shrink-0 text-red-400">•</span>
                          Call the National Cyber Crime Helpline:{" "}
                          <strong className="font-semibold">1930</strong>
                        </li>
                        <li className="flex items-start gap-2">
                          <span className="mt-0.5 shrink-0 text-red-400">•</span>
                          Report online at{" "}
                          <a
                            href="https://cybercrime.gov.in"
                            target="_blank"
                            rel="noopener noreferrer"
                            className="underline underline-offset-2 hover:text-red-700"
                          >
                            cybercrime.gov.in
                          </a>
                        </li>
                        <li className="flex items-start gap-2">
                          <span className="mt-0.5 shrink-0 text-red-400">•</span>
                          Keep the original file, screenshots and links as evidence.
                          Do not delete anything.
                        </li>
                      </ul>
                    </div>
                  )}
                </div>
              </div>
            </div>

            {/* Collapsible Technical Details */}
            <details className="group">
              <summary className="flex items-center justify-between px-5 py-3 text-xs font-semibold text-slate-400 uppercase tracking-wide hover:bg-slate-50 select-none cursor-pointer">
                Technical details
                <ChevronDown className="h-4 w-4 text-slate-400 group-open:rotate-180 transition-transform duration-200" />
              </summary>
              <div className="px-5 pb-5 pt-2 grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs text-slate-700">
                {/* EfficientNet */}
                <div className="bg-slate-50 rounded-xl p-3 space-y-2 border border-slate-100">
                  <div className="flex items-center justify-between">
                    <span className="flex items-center gap-1.5 font-medium">
                      <Cpu className="h-3.5 w-3.5 text-blue-500" /> EfficientNet-B0 (FP32)
                    </span>
                    <span className="font-mono font-bold">
                      {Math.round(inferenceResult.p_eff * 100)}% fake
                    </span>
                  </div>
                  <div className="h-1.5 bg-slate-200 rounded-full overflow-hidden">
                    <div
                      className={`h-full rounded-full ${inferenceResult.p_eff >= 0.5 ? "bg-red-500" : "bg-emerald-500"}`}
                      style={{ width: `${Math.round(inferenceResult.p_eff * 100)}%` }}
                    />
                  </div>
                  <p className="text-slate-400">AUC 0.954 · 16 MB · val-AUC 0.9513</p>
                </div>

                {/* ViT */}
                <div className="bg-slate-50 rounded-xl p-3 space-y-2 border border-slate-100">
                  <div className="flex items-center justify-between">
                    <span className="flex items-center gap-1.5 font-medium">
                      <Brain className="h-3.5 w-3.5 text-purple-500" /> ViT-Tiny (FP32)
                    </span>
                    <span className="font-mono font-bold">
                      {Math.round(inferenceResult.p_vit * 100)}% fake
                    </span>
                  </div>
                  <div className="h-1.5 bg-slate-200 rounded-full overflow-hidden">
                    <div
                      className={`h-full rounded-full ${inferenceResult.p_vit >= 0.5 ? "bg-red-500" : "bg-emerald-500"}`}
                      style={{ width: `${Math.round(inferenceResult.p_vit * 100)}%` }}
                    />
                  </div>
                  <p className="text-slate-400">AUC 0.958 · 22 MB · val-AUC 0.9515</p>
                </div>

                {/* Ensemble */}
                <div className="sm:col-span-2 bg-slate-50 rounded-xl p-3 border border-slate-100">
                  <div className="flex items-center justify-between mb-1">
                    <span className="font-medium">Ensemble (average probability)</span>
                    <span className="font-mono font-bold">
                      {Math.round(inferenceResult.p_ens * 100)}% fake
                    </span>
                  </div>
                  <p className="text-slate-400">
                    Decision: p ≥ 0.50 → Fake, p &lt; 0.50 → Real
                  </p>
                  <p className="text-slate-400 mt-1">
                    Ensemble AUC 0.957 · 88.8% accuracy on 9,470 test images (EfficientNet FP32 + ViT FP32)
                  </p>
                </div>

                {/* Region shares */}
                {explanation && (
                  <div className="sm:col-span-2 space-y-2">
                    <p className="font-medium text-slate-600">Heatmap share by facial region</p>
                    <div className="grid grid-cols-3 gap-2">
                      {Object.entries(explanation.regionShares).map(([region, share]) => (
                        <div key={region} className="bg-white border border-slate-100 rounded-lg p-2">
                          <div className="flex justify-between mb-1">
                            <span className="capitalize text-slate-600">{region}</span>
                            <span className="font-mono font-semibold">{share}%</span>
                          </div>
                          <div className="h-1 bg-slate-200 rounded-full overflow-hidden">
                            <div
                              className={`h-full ${region === explanation.topRegion ? "bg-blue-500" : "bg-slate-300"}`}
                              style={{ width: `${Math.min(100, share * 2)}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </details>
          </section>
        )}

      </main>

      {/* ── Footer ── */}
      <footer className="border-t border-slate-200 py-4 text-center text-xs text-slate-400">
        Explainable Deepfake Detection
      </footer>
    </div>
  );
}

"use client";

import React from "react";
import { CheckCircle2, AlertOctagon, HelpCircle, Activity, Brain, Cpu, MessageSquareQuote } from "lucide-react";
import { ExplanationMetrics } from "../lib/explainability";

interface ResultCardProps {
  verdict: "REAL" | "FAKE" | "UNCERTAIN";
  p_eff: number;
  p_vit: number;
  p_ens: number;
  explanation: ExplanationMetrics | null;
}

export function ResultCard({
  verdict,
  p_eff,
  p_vit,
  p_ens,
  explanation,
}: ResultCardProps) {
  const confPct = Math.round(
    (verdict === "FAKE" ? p_ens : verdict === "REAL" ? 1.0 - p_ens : p_ens) * 100
  );

  const getVerdictStyle = () => {
    switch (verdict) {
      case "FAKE":
        return {
          bg: "bg-red-500/15 border-red-500/40 text-red-400",
          badge: "bg-red-600 text-white",
          icon: <AlertOctagon className="h-6 w-6 text-red-400" />,
          title: "Deepfake Manipulation Detected",
        };
      case "REAL":
        return {
          bg: "bg-emerald-500/15 border-emerald-500/40 text-emerald-400",
          badge: "bg-emerald-600 text-white",
          icon: <CheckCircle2 className="h-6 w-6 text-emerald-400" />,
          title: "Authentic Facial Media",
        };
      case "UNCERTAIN":
      default:
        return {
          bg: "bg-amber-500/15 border-amber-500/40 text-amber-400",
          badge: "bg-amber-600 text-white",
          icon: <HelpCircle className="h-6 w-6 text-amber-400" />,
          title: "Uncertain / Model Disagreement",
        };
    }
  };

  const style = getVerdictStyle();

  const regionLabels: Record<string, string> = {
    mouth: "Mouth / Perioral",
    jawline: "Jawline Contour",
    eyes: "Eyes / Periorbital",
    nose: "Nose",
    cheeks: "Cheeks",
    forehead: "Forehead",
  };

  return (
    <div className="space-y-5 bg-slate-900/60 p-6 rounded-2xl border border-slate-800 backdrop-blur-md">
      {/* Verdict Header */}
      <div className={`p-4 rounded-xl border flex items-center justify-between ${style.bg}`}>
        <div className="flex items-center gap-3">
          {style.icon}
          <div>
            <div className="flex items-center gap-2">
              <span className={`px-2.5 py-0.5 rounded-full text-xs font-bold tracking-wider ${style.badge}`}>
                {verdict}
              </span>
              <span className="text-xs text-slate-400">Confidence Score</span>
            </div>
            <h3 className="text-lg font-bold text-slate-100 mt-0.5">{style.title}</h3>
          </div>
        </div>
        <div className="text-right">
          <span className="text-3xl font-extrabold font-mono text-slate-100">{confPct}%</span>
        </div>
      </div>

      {/* Written Rule-Based Explanation */}
      {explanation && (
        <div className="rounded-xl border border-blue-500/30 bg-blue-950/20 p-4">
          <div className="flex items-start gap-2.5">
            <MessageSquareQuote className="h-5 w-5 text-blue-400 shrink-0 mt-0.5" />
            <div className="space-y-1">
              <span className="text-xs font-bold uppercase tracking-wider text-blue-300">
                Automated Explanation
              </span>
              <p className="text-sm text-slate-200 leading-relaxed font-medium">
                {explanation.explanationText}
              </p>
            </div>
          </div>
        </div>
      )}

      {/* Dual Backbone Model Consensus */}
      <div className="space-y-3">
        <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
          <Activity className="h-4 w-4 text-slate-500" /> Model Ensemble Consensus
        </h4>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
          {/* EfficientNet Card */}
          <div className="bg-slate-800/50 p-3 rounded-xl border border-slate-700/50 space-y-2">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 text-slate-300 font-medium">
                <Cpu className="h-4 w-4 text-indigo-400" /> EfficientNet-B0
              </span>
              <span className="font-mono font-bold text-slate-200">{Math.round(p_eff * 100)}% Fake</span>
            </div>
            <div className="w-full bg-slate-700 h-2 rounded-full overflow-hidden">
              <div
                className={`h-full transition-all duration-500 ${
                  p_eff > 0.5 ? "bg-red-500" : "bg-emerald-500"
                }`}
                style={{ width: `${Math.round(p_eff * 100)}%` }}
              />
            </div>
          </div>

          {/* ViT-Tiny Card */}
          <div className="bg-slate-800/50 p-3 rounded-xl border border-slate-700/50 space-y-2">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 text-slate-300 font-medium">
                <Brain className="h-4 w-4 text-purple-400" /> ViT-Tiny
              </span>
              <span className="font-mono font-bold text-slate-200">{Math.round(p_vit * 100)}% Fake</span>
            </div>
            <div className="w-full bg-slate-700 h-2 rounded-full overflow-hidden">
              <div
                className={`h-full transition-all duration-500 ${
                  p_vit > 0.5 ? "bg-red-500" : "bg-emerald-500"
                }`}
                style={{ width: `${Math.round(p_vit * 100)}%` }}
              />
            </div>
          </div>
        </div>
      </div>

      {/* Facial Region Heatmap Shares */}
      {explanation && (
        <div className="space-y-3 pt-1">
          <div className="flex items-center justify-between">
            <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Facial Landmark Heatmap Share
            </h4>
            <div className="text-[11px] text-slate-400">
              Boundary: <span className="text-slate-200 font-semibold">{explanation.boundaryShare}%</span> | Interior: <span className="text-slate-200 font-semibold">{explanation.interiorShare}%</span>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
            {Object.entries(explanation.regionShares).map(([region, share]) => {
              const isTop = region === explanation.topRegion;
              return (
                <div
                  key={region}
                  className={`p-2.5 rounded-lg border text-xs transition-all ${
                    isTop
                      ? "bg-blue-900/30 border-blue-500/50 text-blue-200"
                      : "bg-slate-800/40 border-slate-700/40 text-slate-300"
                  }`}
                >
                  <div className="flex items-center justify-between mb-1">
                    <span className="capitalize font-medium">{regionLabels[region] || region}</span>
                    <span className="font-mono font-bold">{share}%</span>
                  </div>
                  <div className="w-full bg-slate-700/60 h-1.5 rounded-full overflow-hidden">
                    <div
                      className={`h-full ${isTop ? "bg-blue-400" : "bg-slate-400"}`}
                      style={{ width: `${Math.min(100, share * 2)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}


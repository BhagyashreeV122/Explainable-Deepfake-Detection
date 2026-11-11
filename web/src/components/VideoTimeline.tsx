"use client";

import React, { useState } from "react";
import { Film, Clock } from "lucide-react";
import { VideoAnalysisResult, FrameResult } from "../lib/videoProcessor";

interface VideoTimelineProps {
  analysis: VideoAnalysisResult;
  onSelectFrame?: (frame: FrameResult) => void;
}

export function VideoTimeline({ analysis, onSelectFrame }: VideoTimelineProps) {
  const [selectedIdx, setSelectedIdx] = useState<number>(0);
  const frames = analysis.timeline;
  const currentFrame = frames[selectedIdx] || null;

  if (frames.length === 0) return null;

  const chartWidth = 600;
  const chartHeight = 120;
  const padding = 20;

  const minTime = frames[0].timestampSec;
  const maxTime = frames[frames.length - 1].timestampSec || minTime + 1;
  const timeSpan = maxTime - minTime || 1;

  const getX = (t: number) => padding + ((t - minTime) / timeSpan) * (chartWidth - 2 * padding);
  const getY = (p: number) => chartHeight - padding - p * (chartHeight - 2 * padding);

  const pointsStr = frames
    .map((f) => `${getX(f.timestampSec)},${getY(f.smoothedProb)}`)
    .join(" ");

  const rawPointsStr = frames
    .map((f) => `${getX(f.timestampSec)},${getY(f.rawProb)}`)
    .join(" ");

  return (
    <div className="space-y-4 bg-white border border-slate-200 rounded-2xl p-5 shadow-sm">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Film className="h-4 w-4 text-slate-500" />
          <h3 className="text-sm font-semibold text-slate-700">Frame-by-frame timeline</h3>
        </div>
        <span className="flex items-center gap-1 text-xs text-slate-400">
          <Clock className="h-3.5 w-3.5" />
          {analysis.validFaceFrames} / {analysis.totalSampledFrames} frames with a face
        </span>
      </div>

      {/* SVG Timeline Chart */}
      <div className="relative bg-slate-50 rounded-xl border border-slate-100 overflow-x-auto">
        <svg viewBox={`0 0 ${chartWidth} ${chartHeight}`} className="w-full h-28 select-none">
          {/* FAKE zone (>= 0.5) */}
          <rect
            x={padding}
            y={getY(1.0)}
            width={chartWidth - 2 * padding}
            height={getY(0.5) - getY(1.0)}
            fill="rgba(239, 68, 68, 0.06)"
          />
          {/* REAL zone (< 0.5) */}
          <rect
            x={padding}
            y={getY(0.5)}
            width={chartWidth - 2 * padding}
            height={getY(0.0) - getY(0.5)}
            fill="rgba(16, 185, 129, 0.06)"
          />
          {/* Decision line at 0.5 */}
          <line
            x1={padding} y1={getY(0.5)}
            x2={chartWidth - padding} y2={getY(0.5)}
            stroke="#94a3b8" strokeDasharray="4 4" strokeWidth="1"
          />

          {/* Raw probabilities (faint dotted) */}
          <polyline
            fill="none"
            stroke="rgba(148,163,184,0.4)"
            strokeWidth="1.5"
            strokeDasharray="2 2"
            points={rawPointsStr}
          />

          {/* Smoothed line */}
          <polyline
            fill="none"
            stroke="#2563eb"
            strokeWidth="2.5"
            strokeLinecap="round"
            strokeLinejoin="round"
            points={pointsStr}
          />

          {/* Clickable frame markers */}
          {frames.map((f, idx) => {
            const cx = getX(f.timestampSec);
            const cy = getY(f.smoothedProb);
            const isSelected = idx === selectedIdx;
            const markerColor = f.smoothedProb >= 0.5 ? "#ef4444" : "#10b981";
            return (
              <g
                key={idx}
                className="cursor-pointer"
                onClick={() => { setSelectedIdx(idx); onSelectFrame?.(f); }}
              >
                <circle
                  cx={cx} cy={cy}
                  r={isSelected ? 6 : 3.5}
                  fill={markerColor}
                  stroke={isSelected ? "#fff" : "transparent"}
                  strokeWidth="2"
                />
              </g>
            );
          })}
        </svg>

        <div className="flex justify-between text-[10px] text-slate-400 px-3 pb-2 font-mono">
          <span>t = {minTime.toFixed(1)}s</span>
          <span>── 50% decision threshold</span>
          <span>t = {maxTime.toFixed(1)}s</span>
        </div>
      </div>

      {/* Selected frame detail */}
      {currentFrame && (
        <div className="bg-slate-50 border border-slate-100 rounded-xl p-3 flex flex-col sm:flex-row items-center gap-3 text-xs">
          <img
            src={currentFrame.thumbnailUrl}
            alt={`Frame at ${currentFrame.timestampSec.toFixed(1)}s`}
            className="w-14 h-14 rounded-lg border border-slate-200 object-cover shrink-0"
          />
          <div className="flex-1 space-y-1">
            <div className="flex items-center gap-2">
              <span className="font-semibold text-slate-700">
                Frame #{currentFrame.frameIdx + 1} · t = {currentFrame.timestampSec.toFixed(1)}s
              </span>
              <span className={`px-2 py-0.5 rounded-full font-bold text-[10px] ${
                currentFrame.verdict === "FAKE"
                  ? "bg-red-100 text-red-700 border border-red-200"
                  : "bg-emerald-100 text-emerald-700 border border-emerald-200"
              }`}>
                {currentFrame.verdict === "FAKE" ? "Fake" : "Real"}
              </span>
            </div>
            <p className="text-slate-500">
              Fake probability: <strong className="text-slate-700">{(currentFrame.smoothedProb * 100).toFixed(1)}%</strong>
            </p>
          </div>
        </div>
      )}
    </div>
  );
}

"use client";

import React, { useEffect, useRef, useState } from "react";
import { Sliders } from "lucide-react";
import { renderHeatmapOverlay } from "../lib/explainability";
import { Point } from "../lib/faceDetection";

interface HeatmapViewerProps {
  alignedCanvas: HTMLCanvasElement | null;
  cnnHeatmap: Float32Array | null;
  vitHeatmap: Float32Array | null;
  ensembleHeatmap: Float32Array | null;
  landmarks?: Point[];
}

export function HeatmapViewer({
  alignedCanvas,
  ensembleHeatmap,
}: HeatmapViewerProps) {
  const [opacity, setOpacity] = useState<number>(0.65);
  const displayCanvasRef = useRef<HTMLCanvasElement>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    if (!alignedCanvas || !displayCanvasRef.current || !overlayCanvasRef.current) return;

    // Draw base face crop
    const baseCtx = displayCanvasRef.current.getContext("2d");
    if (baseCtx) {
      baseCtx.clearRect(0, 0, 224, 224);
      baseCtx.drawImage(alignedCanvas, 0, 0, 224, 224);
    }

    // Always show ensemble heatmap
    if (ensembleHeatmap) {
      renderHeatmapOverlay(overlayCanvasRef.current, ensembleHeatmap, opacity);
    }
  }, [alignedCanvas, ensembleHeatmap, opacity]);

  return (
    <div className="flex flex-col items-center gap-3 w-fit">
      {/* Canvas */}
      <div className="relative w-[224px] h-[224px] rounded-xl overflow-hidden shadow border border-slate-200 bg-slate-100">
        <canvas
          ref={displayCanvasRef}
          width={224}
          height={224}
          className="absolute inset-0 w-full h-full object-cover"
        />
        <canvas
          ref={overlayCanvasRef}
          width={224}
          height={224}
          className="absolute inset-0 w-full h-full object-cover pointer-events-none"
        />
      </div>

      {/* Colour legend */}
      <div className="w-full flex items-center justify-between text-[10px] text-slate-400">
        <span>Low</span>
        <div className="h-1.5 flex-1 mx-2 rounded-full bg-gradient-to-r from-blue-500 via-green-400 via-yellow-400 to-red-500" />
        <span>High</span>
      </div>

      {/* Opacity slider */}
      <div className="w-full space-y-1">
        <div className="flex items-center justify-between text-[10px] text-slate-400">
          <span className="flex items-center gap-1"><Sliders className="h-3 w-3" /> Opacity</span>
          <span className="font-mono text-slate-600">{Math.round(opacity * 100)}%</span>
        </div>
        <input
          type="range"
          min="0"
          max="1"
          step="0.05"
          value={opacity}
          onChange={(e) => setOpacity(parseFloat(e.target.value))}
          className="w-full h-1.5 bg-slate-200 rounded-lg appearance-none cursor-pointer"
        />
      </div>
    </div>
  );
}

import React from "react";
import { AlertTriangle, ShieldCheck, Info } from "lucide-react";

export function LimitationsNotice() {
  return (
    <div className="rounded-xl border border-amber-500/30 bg-amber-950/20 p-5 backdrop-blur-sm">
      <div className="flex items-start gap-3">
        <AlertTriangle className="h-5 w-5 text-amber-400 shrink-0 mt-0.5" />
        <div className="space-y-2 text-sm text-amber-200/90">
          <h4 className="font-semibold text-amber-300 uppercase tracking-wider text-xs">
            Forensic Scope & Limitations Notice
          </h4>
          <p>
            This system evaluates fine-grained facial manipulation artifacts using a dual-backbone
            ensemble (<strong>ViT-Tiny</strong> Attention Rollout &amp; <strong>EfficientNet-B0</strong> Feature CAM)
            trained specifically on facial reenactment and identity face-swap datasets
            (<em>FaceForensics++</em> and <em>Celeb-DF v2</em>).
          </p>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-2 text-xs">
            <div className="flex items-start gap-2 bg-black/30 p-2.5 rounded-lg border border-amber-500/20">
              <ShieldCheck className="h-4 w-4 text-emerald-400 shrink-0 mt-0.5" />
              <div>
                <span className="font-semibold text-emerald-300">Supported Target Domain:</span>
                <p className="text-slate-300 mt-0.5">
                  Facial identity swaps, expression reenactment, boundary blending seam artifacts, and digital compression perturbations.
                </p>
              </div>
            </div>
            <div className="flex items-start gap-2 bg-black/30 p-2.5 rounded-lg border border-amber-500/20">
              <Info className="h-4 w-4 text-amber-400 shrink-0 mt-0.5" />
              <div>
                <span className="font-semibold text-amber-300">Out of Scope:</span>
                <p className="text-slate-300 mt-0.5">
                  Not intended for fully synthetic text-to-image generators (e.g. Midjourney, DALL-E, Stable Diffusion) or audio-only forgery.
                </p>
              </div>
            </div>
          </div>
          <p className="text-[11px] text-amber-400/80 italic pt-1">
            * Disclaimer: Heatmaps and confidence scores reflect neural activation patterns and statistical evidence, not forensic proof or legal certitude.
          </p>
        </div>
      </div>
    </div>
  );
}


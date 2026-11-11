"use client";

import React, { useRef, useState } from "react";
import { UploadCloud, Camera, Video, Image as ImageIcon, Loader2 } from "lucide-react";

interface UploadZoneProps {
  onImageSelected: (img: HTMLImageElement) => void;
  onVideoSelected: (file: File) => void;
  isLoading: boolean;
  statusMessage?: string;
}

export function UploadZone({
  onImageSelected,
  onVideoSelected,
  isLoading,
  statusMessage,
}: UploadZoneProps) {
  const [isWebcamActive, setIsWebcamActive] = useState(false);
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    if (file.type.startsWith("video/")) {
      onVideoSelected(file);
    } else if (file.type.startsWith("image/")) {
      const img = new Image();
      img.onload = () => onImageSelected(img);
      img.src = URL.createObjectURL(file);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    const file = e.dataTransfer.files?.[0];
    if (!file) return;

    if (file.type.startsWith("video/")) {
      onVideoSelected(file);
    } else if (file.type.startsWith("image/")) {
      const img = new Image();
      img.onload = () => onImageSelected(img);
      img.src = URL.createObjectURL(file);
    }
  };

  const startWebcam = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, facingMode: "user" },
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.play();
      }
      setIsWebcamActive(true);
    } catch (err) {
      alert("Unable to access webcam: " + err);
    }
  };

  const stopWebcam = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setIsWebcamActive(false);
  };

  const captureWebcamSnapshot = () => {
    if (!videoRef.current) return;
    const canvas = document.createElement("canvas");
    canvas.width = videoRef.current.videoWidth || 640;
    canvas.height = videoRef.current.videoHeight || 480;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      ctx.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);
      const img = new Image();
      img.onload = () => {
        stopWebcam();
        onImageSelected(img);
      };
      img.src = canvas.toDataURL("image/jpeg", 0.95);
    }
  };

  return (
    <div className="space-y-4">
      {/* Upload Box */}
      <div
        onDragOver={(e) => e.preventDefault()}
        onDrop={handleDrop}
        className={`relative border-2 border-dashed rounded-2xl p-8 flex flex-col items-center justify-center text-center transition-all ${
          isLoading
            ? "border-blue-400/60 bg-blue-50 pointer-events-none"
            : "border-slate-300 hover:border-blue-500 bg-white hover:bg-blue-50 cursor-pointer"
        }`}
        onClick={() => !isLoading && !isWebcamActive && fileInputRef.current?.click()}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept="image/*,video/*"
          className="hidden"
          onChange={handleFileChange}
        />

        {isLoading ? (
          <div className="flex flex-col items-center gap-3">
            <Loader2 className="h-10 w-10 text-blue-500 animate-spin" />
            <div className="space-y-1">
              <h4 className="text-sm font-semibold text-slate-700">Analysing…</h4>
              <p className="text-xs text-blue-600">{statusMessage || "Running ONNX Runtime WebAssembly…"}</p>
            </div>
          </div>
        ) : isWebcamActive ? (
          <div className="flex flex-col items-center gap-4 w-full max-w-sm" onClick={(e) => e.stopPropagation()}>
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className="w-full rounded-xl border border-slate-300 bg-black aspect-video object-cover"
            />
            <div className="flex gap-2 w-full">
              <button
                type="button"
                onClick={captureWebcamSnapshot}
                className="flex-1 bg-blue-600 hover:bg-blue-700 text-white font-medium py-2 rounded-xl text-xs transition-colors flex items-center justify-center gap-1.5"
              >
                <Camera className="h-4 w-4" /> Capture Snapshot
              </button>
              <button
                type="button"
                onClick={stopWebcam}
                className="bg-slate-100 hover:bg-slate-200 text-slate-700 py-2 px-4 rounded-xl text-xs transition-colors"
              >
                Cancel
              </button>
            </div>
          </div>
        ) : (
          <div className="flex flex-col items-center gap-3">
            <div className="p-4 rounded-full bg-blue-50 border border-blue-100 text-blue-500 shadow-inner">
              <UploadCloud className="h-8 w-8" />
            </div>
            <div>
              <p className="text-sm font-semibold text-slate-700">
                Drop an image or video here, or click to browse
              </p>
              <p className="text-xs text-slate-400 mt-1">
                JPG · PNG · WEBP · MP4 · WEBM
              </p>
            </div>

            <div className="flex gap-2 pt-2" onClick={(e) => e.stopPropagation()}>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="px-3 py-1.5 rounded-lg bg-slate-100 hover:bg-slate-200 border border-slate-200 text-slate-700 text-xs flex items-center gap-1.5 transition-colors"
              >
                <ImageIcon className="h-3.5 w-3.5 text-blue-500" /> Choose Image
              </button>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="px-3 py-1.5 rounded-lg bg-slate-100 hover:bg-slate-200 border border-slate-200 text-slate-700 text-xs flex items-center gap-1.5 transition-colors"
              >
                <Video className="h-3.5 w-3.5 text-purple-500" /> Choose Video
              </button>
              <button
                type="button"
                onClick={startWebcam}
                className="px-3 py-1.5 rounded-lg bg-slate-100 hover:bg-slate-200 border border-slate-200 text-slate-700 text-xs flex items-center gap-1.5 transition-colors"
              >
                <Camera className="h-3.5 w-3.5 text-emerald-500" /> Use Webcam
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}


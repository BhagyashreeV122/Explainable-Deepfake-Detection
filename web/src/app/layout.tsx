import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Explainable Deepfake Detector | Dual-Backbone AI Ensemble",
  description: "Client-side explainable deepfake detection using ViT-Tiny and EfficientNet-B0 ONNX Runtime with facial landmark explainability.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-slate-950 text-slate-100 antialiased">
        {children}
      </body>
    </html>
  );
}


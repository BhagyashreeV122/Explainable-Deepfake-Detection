"""Video inference pipeline with 1-2 fps frame sampling, per-frame face detection,

temporal smoothing, UNCERTAIN gating, probability timeline, and consistently flagged region tracking.
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np
from PIL import Image
import torch
import yaml

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.face_alignment import FaceAligner
from src.data.transforms import get_val_transforms
from src.explainability.explainer import CNNExplainer, ViTExplainer, get_explainer
from src.explainability.region_explainer import analyze_regions
from src.models.detector import DeepfakeDetector
from src.utils.logger import get_logger
from src.utils.visualize import plot_video_probability_timeline

logger = get_logger("video_pipeline")


def apply_exponential_smoothing(values: List[float], alpha: float = 0.55) -> List[float]:
    """Apply causal exponential moving average (EMA) temporal smoothing.

    Args:
        values: Raw sequence of probability values.
        alpha: Smoothing factor in (0, 1]. Higher alpha weights current frame more heavily.

    Returns:
        List of smoothed probability values.
    """
    if not values:
        return []
    smoothed = []
    curr = values[0]
    for v in values:
        curr = alpha * v + (1.0 - alpha) * curr
        smoothed.append(float(curr))
    return smoothed


class VideoInferencePipeline:
    """Video inference pipeline with temporal smoothing, probability timelines, and region tracking."""

    def __init__(
        self,
        config_path: str = "configs/config.yaml",
        cnn_checkpoint: Optional[str] = None,
        vit_checkpoint: Optional[str] = None,
        device: Optional[str] = None,
        sample_fps: float = 2.0,
        max_frames: int = 60,
        min_valid_frames: int = 3,
        crop_margin: float = 0.25,
        target_size: int = 224,
    ) -> None:
        """Initialize models, face aligner, and video sampling parameters."""
        self.config_path = Path(config_path)
        if not self.config_path.exists():
            self.config_path = PROJECT_ROOT / config_path
        with open(self.config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Video pipeline compute device: {self.device}")

        self.sample_fps = sample_fps
        self.max_frames = max_frames
        self.min_valid_frames = min_valid_frames
        self.target_size = target_size
        self.val_transform = get_val_transforms(image_size=self.target_size)

        # Thresholds
        eval_cfg = self.cfg.get("evaluation", {})
        self.uncertain_low = float(eval_cfg.get("uncertain_threshold_low", 0.40))
        self.uncertain_high = float(eval_cfg.get("uncertain_threshold_high", 0.60))
        self.disagreement_threshold = float(eval_cfg.get("disagreement_threshold", 0.30))

        # Checkpoints resolution
        ckpt_dir = Path(self.cfg.get("outputs", {}).get("checkpoint_dir", "outputs/checkpoints"))
        if not ckpt_dir.is_absolute():
            ckpt_dir = PROJECT_ROOT / ckpt_dir

        cnn_path = Path(cnn_checkpoint) if cnn_checkpoint else (ckpt_dir / "best_efficientnet_b0.pt")
        if not cnn_path.exists():
            cnn_path = ckpt_dir / "best_model.pt"

        vit_path = Path(vit_checkpoint) if vit_checkpoint else (ckpt_dir / "best_vit_tiny_patch16_224.pt")

        # Load CNN model
        self.cnn_model = DeepfakeDetector("efficientnet_b0", pretrained=False)
        if cnn_path.exists():
            logger.info(f"Loading CNN weights: {cnn_path}")
            ckpt = torch.load(cnn_path, map_location=self.device)
            self.cnn_model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        self.cnn_model.to(self.device).eval()

        # Load ViT model
        self.has_vit = vit_path.exists()
        self.vit_model = DeepfakeDetector("vit_tiny_patch16_224", pretrained=False)
        if self.has_vit:
            logger.info(f"Loading ViT weights: {vit_path}")
            ckpt = torch.load(vit_path, map_location=self.device)
            self.vit_model.load_state_dict(ckpt.get("model_state_dict", ckpt))
            self.vit_model.to(self.device).eval()

        # Explainers
        self.cnn_explainer = CNNExplainer(self.cnn_model, method="gradient_free")
        self.vit_explainer = ViTExplainer(self.vit_model) if self.has_vit else None

        # Face detector & aligner
        self.face_aligner = FaceAligner(crop_margin=crop_margin, target_size=target_size)

    def sample_video_frames(self, video_path: Path) -> Tuple[List[Tuple[int, float, np.ndarray]], float, int]:
        """Sample video frames at 1-2 fps capped at max_frames.

        Returns:
            Tuple of (sampled_frames_list, video_fps, total_frames_in_video).
            Each item in sampled_frames_list is (frame_idx, timestamp_seconds, bgr_frame).
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise IOError(f"Could not open video file: {video_path}")

        vid_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            return [], vid_fps, 0

        # Calculate step in frames corresponding to desired sample_fps
        frame_interval = max(1, int(round(vid_fps / self.sample_fps)))
        candidate_indices = list(range(0, total_frames, frame_interval))

        # Cap to max_frames evenly across duration
        if len(candidate_indices) > self.max_frames:
            step_stride = len(candidate_indices) / self.max_frames
            candidate_indices = [candidate_indices[int(i * step_stride)] for i in range(self.max_frames)]

        sampled_frames = []
        for fidx in candidate_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue
            timestamp = round(float(fidx) / vid_fps, 2)
            sampled_frames.append((fidx, timestamp, frame))

        cap.release()
        return sampled_frames, vid_fps, total_frames

    def analyze_video(
        self,
        video_input: Union[str, Path],
        output_dir: Optional[Union[str, Path]] = "outputs/video_analysis",
        save_timeline: bool = True,
    ) -> Dict[str, Any]:
        """Perform end-to-end deepfake detection on video.

        Returns:
            Dict containing video verdict, probabilities, timeline, and consistently flagged regions.
        """
        video_path = Path(video_input)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        video_name = video_path.stem
        out_dir = Path(output_dir) if output_dir else Path("outputs/video_analysis")

        # 1. Sample frames
        sampled_frames, vid_fps, total_frames = self.sample_video_frames(video_path)
        duration_sec = round(float(total_frames) / vid_fps, 2) if vid_fps > 0 else 0.0
        logger.info(
            f"Analyzing '{video_name}' (duration: {duration_sec}s, total frames: {total_frames}, "
            f"sampled: {len(sampled_frames)} frames @ ~{self.sample_fps} fps)"
        )

        timeline: List[Dict[str, Any]] = []
        raw_fake_probs: List[float] = []
        region_tracking: Dict[str, List[float]] = {
            "forehead": [], "eyes": [], "nose": [], "mouth": [], "cheeks": [], "jawline": [], "boundary": [], "interior": []
        }

        skipped_frames = 0
        valid_frames = 0

        # 2. Per-frame face detection and inference
        for fidx, t_sec, frame_bgr in sampled_frames:
            # Face detection + alignment
            crop_bgr, detected, bbox = self.face_aligner.detect_and_align(frame_bgr, return_bbox=True)
            if not detected or crop_bgr is None:
                skipped_frames += 1
                continue

            valid_frames += 1
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            crop_pil = Image.fromarray(crop_rgb)
            tensor_in = self.val_transform(crop_pil).unsqueeze(0).to(self.device)

            # Model predictions
            with torch.no_grad():
                out_cnn = self.cnn_model(tensor_in)
                p_cnn = float(torch.softmax(out_cnn, dim=1)[0, 1].item())

                if self.has_vit and self.vit_explainer:
                    out_vit = self.vit_model(tensor_in)
                    p_vit = float(torch.softmax(out_vit, dim=1)[0, 1].item())
                    p_fake = float((p_cnn + p_vit) / 2.0)
                    disagreement = abs(p_cnn - p_vit)
                else:
                    p_vit = p_cnn
                    p_fake = p_cnn
                    disagreement = 0.0

            raw_fake_probs.append(p_fake)

            # Explainability heatmap & region shares
            pred_class = 1 if p_fake >= 0.5 else 0
            heatmap = self.cnn_explainer.explain(tensor_in, class_idx=pred_class)
            reg_info = analyze_regions(
                heatmap=heatmap,
                verdict="FAKE" if pred_class == 1 else "REAL",
                confidence=(p_fake if pred_class == 1 else (1.0 - p_fake)) * 100,
            )

            # Identify top suspicious region on this frame
            sub_shares = {k: v for k, v in reg_info["region_shares"].items() if k not in ["boundary", "interior"]}
            top_region = max(sub_shares.items(), key=lambda x: x[1])[0] if sub_shares else "central"

            # If frame is suspicious, accumulate region shares for consistent tracking
            if p_fake > 0.50:
                for r_name, r_val in reg_info["region_shares"].items():
                    if r_name in region_tracking:
                        region_tracking[r_name].append(r_val)

            timeline.append({
                "frame_idx": fidx,
                "timestamp": t_sec,
                "prob_fake": round(p_fake, 4),
                "prob_real": round(1.0 - p_fake, 4),
                "p_cnn": round(p_cnn, 4),
                "p_vit": round(p_vit, 4),
                "disagreement": round(disagreement, 4),
                "top_region": top_region,
                "region_shares": reg_info["region_shares"],
            })

        # 3. Minimum valid frames check
        if valid_frames < self.min_valid_frames:
            logger.warning(f"Video {video_name} had only {valid_frames} valid face frames (< {self.min_valid_frames})!")
            return {
                "video_name": video_name,
                "video_path": str(video_path),
                "duration_sec": duration_sec,
                "total_frames": total_frames,
                "sampled_frames_count": len(sampled_frames),
                "valid_frames_count": valid_frames,
                "skipped_frames_count": skipped_frames,
                "verdict": "UNCERTAIN",
                "prob_fake": 0.50,
                "prob_real": 0.50,
                "confidence": 50.0,
                "reason": f"Insufficient valid face detections ({valid_frames} < {self.min_valid_frames} frames)",
                "explanation": "UNCERTAIN: Insufficient clear face detections across sampled video frames. Cannot establish reliable verdict.",
                "timeline": [],
                "consistently_flagged_regions": {},
            }

        # 4. Temporal smoothing
        smoothed_probs = apply_exponential_smoothing(raw_fake_probs, alpha=0.55)
        for i, item in enumerate(timeline):
            item["prob_smooth"] = round(smoothed_probs[i], 4)

        # 5. Aggregation: median and top-k mean
        median_prob = float(np.median(raw_fake_probs))
        k = max(1, int(round(len(raw_fake_probs) * 0.15)))  # top 15% most suspicious frames
        top_k_mean = float(np.mean(sorted(raw_fake_probs, reverse=True)[:k]))

        # Combined video probability (weighted 50% median + 50% top-k mean)
        agg_prob_fake = float(0.50 * median_prob + 0.50 * top_k_mean)
        agg_prob_real = float(1.0 - agg_prob_fake)

        # 6. Consistently flagged regions analysis
        consistently_flagged = {}
        for r_name, vals in region_tracking.items():
            if len(vals) > 0:
                consistently_flagged[r_name] = round(float(np.mean(vals)), 4)

        # Top consistently flagged anatomical region
        sub_flagged = {k: v for k, v in consistently_flagged.items() if k not in ["boundary", "interior"]}
        if sub_flagged:
            sorted_flagged = sorted(sub_flagged.items(), key=lambda x: x[1], reverse=True)
            top1_name, top1_val = sorted_flagged[0]
            top2_name, top2_val = sorted_flagged[1] if len(sorted_flagged) > 1 else ("", 0.0)

            if top1_name == "mouth" and top2_name == "jawline":
                dominant_flagged = "mouth/jaw boundary"
            else:
                dominant_flagged = f"{top1_name} region"
        else:
            dominant_flagged = "facial perimeter"

        # 7. Final video verdict determination
        if self.uncertain_low <= agg_prob_fake <= self.uncertain_high:
            verdict = "UNCERTAIN"
            confidence = agg_prob_fake * 100.0 if agg_prob_fake >= 0.5 else agg_prob_real * 100.0
            explanation = (
                f"UNCERTAIN ({confidence:.0f}%): aggregated video probability is marginal near 50%; "
                f"fluctuations across temporal sequence preclude a definitive call. "
                f"Note: this is model activation evidence, not forensic proof."
            )
        elif agg_prob_fake > self.uncertain_high:
            verdict = "FAKE"
            confidence = agg_prob_fake * 100.0
            explanation = (
                f"FAKE ({confidence:.0f}%): suspicious synthetic manipulation consistently flagged on {dominant_flagged} "
                f"across {valid_frames} sampled frames (top-15% peak: {top_k_mean * 100:.0f}%). "
                f"Note: this is model activation evidence, not forensic proof."
            )
        else:
            verdict = "REAL"
            confidence = agg_prob_real * 100.0
            explanation = (
                f"REAL ({confidence:.0f}%): no consistently suspicious manipulation regions detected across {valid_frames} "
                f"sampled frames; per-frame probabilities remain uniformly low. "
                f"Note: this is model activation evidence, not forensic proof."
            )

        # 8. Output artifacts
        timeline_png_path = None
        if save_timeline:
            out_dir.mkdir(parents=True, exist_ok=True)
            timeline_png_path = out_dir / f"{video_name}_timeline.png"
            plot_video_probability_timeline(
                timeline_records=timeline,
                verdict=verdict,
                confidence=confidence,
                video_name=video_name,
                save_path=str(timeline_png_path),
                uncertain_low=self.uncertain_low,
                uncertain_high=self.uncertain_high,
            )
            logger.info(f"Timeline plot saved to: {timeline_png_path}")

            # Save JSON report
            report_json_path = out_dir / f"{video_name}_report.json"
            summary_dict = {
                "video_name": video_name,
                "duration_sec": duration_sec,
                "total_frames": total_frames,
                "valid_frames": valid_frames,
                "skipped_frames": skipped_frames,
                "verdict": verdict,
                "prob_fake": round(agg_prob_fake, 4),
                "prob_real": round(agg_prob_real, 4),
                "median_prob": round(median_prob, 4),
                "top_k_mean": round(top_k_mean, 4),
                "confidence": round(confidence, 2),
                "explanation": explanation,
                "dominant_flagged_region": dominant_flagged,
                "consistently_flagged_regions": consistently_flagged,
                "timeline_plot": str(timeline_png_path),
            }
            with open(report_json_path, "w", encoding="utf-8") as f:
                json.dump(summary_dict, f, indent=2)

        return {
            "video_name": video_name,
            "video_path": str(video_path),
            "duration_sec": duration_sec,
            "total_frames": total_frames,
            "sampled_frames_count": len(sampled_frames),
            "valid_frames_count": valid_frames,
            "skipped_frames_count": skipped_frames,
            "verdict": verdict,
            "prob_fake": agg_prob_fake,
            "prob_real": agg_prob_real,
            "median_prob": median_prob,
            "top_k_mean": top_k_mean,
            "confidence": confidence,
            "explanation": explanation,
            "dominant_flagged_region": dominant_flagged,
            "consistently_flagged_regions": consistently_flagged,
            "timeline": timeline,
            "timeline_plot_path": str(timeline_png_path) if timeline_png_path else None,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze video for deepfake manipulation with temporal timeline")
    parser.add_argument("--video", type=str, required=True, help="Path to input video file (MP4, AVI, MOV)")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config YAML")
    parser.add_argument("--sample-fps", type=float, default=2.0, help="Sampling frame rate (1.0 to 2.0 fps)")
    parser.add_argument("--max-frames", type=int, default=60, help="Cap maximum sampled frames")
    parser.add_argument("--output-dir", type=str, default="outputs/video_analysis", help="Output directory")
    args = parser.parse_args()

    pipeline = VideoInferencePipeline(
        config_path=args.config,
        sample_fps=args.sample_fps,
        max_frames=args.max_frames,
    )

    res = pipeline.analyze_video(video_input=args.video, output_dir=args.output_dir, save_timeline=True)

    print("\n" + "=" * 65)
    print("               VIDEO INFERENCE RESULT")
    print("=" * 65)
    print(f"Video File        : {res['video_name']}")
    print(f"Duration          : {res['duration_sec']}s ({res['total_frames']} total frames)")
    print(f"Valid Face Frames : {res['valid_frames_count']} (Skipped: {res['skipped_frames_count']})")
    print("-" * 65)
    print(f"VERDICT           : {res['verdict']}")
    print(f"Confidence        : {res['confidence']:.1f}%")
    print(f"Aggregated P(Fake): {res['prob_fake'] * 100:.2f}% (Median: {res.get('median_prob', 0)*100:.1f}%, Top-k: {res.get('top_k_mean', 0)*100:.1f}%)")
    print(f"Explanation       : {res['explanation']}")
    if res.get("dominant_flagged_region"):
        print(f"Flagged Region    : {res['dominant_flagged_region']}")
    if res.get("timeline_plot_path"):
        print(f"Timeline Chart    : {res['timeline_plot_path']}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()


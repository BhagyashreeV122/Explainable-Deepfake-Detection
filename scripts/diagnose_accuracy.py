"""Diagnostic script to evaluate accuracy, AUC, and F1 across PyTorch FP32, ONNX FP32,

and ONNX INT8 models on FF++ and Celeb-DF test sets (frame-level and video-level),
inspect pre-trained and checkpoint weights, and compare Python vs Browser pipelines.
"""

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple
import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import FaceDataset
from src.data.transforms import get_val_transforms
from src.evaluation.metrics import compute_metrics, compute_video_level_metrics
from src.models.detector import DeepfakeDetector
from src.utils.seed import set_seed


def evaluate_model_on_dataset(
    predict_fn,
    dataset_name: str,
    manifest_path: str = "data/faces/manifest.csv",
    split: str = "test",
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Evaluate a predictor function returning (frame_metrics, video_metrics)."""
    val_tf = get_val_transforms(image_size=224)
    ds = FaceDataset(manifest_df=manifest_path, split=split, dataset=dataset_name, transform=val_tf)
    loader = DataLoader(ds, batch_size=1, shuffle=False)

    labels = []
    probs = []
    video_ids = []

    for img, lbl, meta in loader:
        prob = predict_fn(img)
        labels.append(int(lbl.item()))
        probs.append(float(prob))
        video_ids.append(meta["video_id"][0])

    frame_metrics = compute_metrics(labels, probs)
    video_metrics = compute_video_level_metrics(video_ids, labels, probs, aggregation="median")
    return frame_metrics, video_metrics


def main() -> None:
    set_seed(42)
    manifest_path = "data/faces/manifest.csv"
    if not Path(manifest_path).exists():
        print(f"Error: {manifest_path} not found.")
        return

    print("=========================================================================================")
    print("                      ACCURACY & PREDICTION DIAGNOSTIC REPORT                            ")
    print("=========================================================================================")

    # -------------------------------------------------------------------------
    # PART 1: EVALUATE PYTORCH FP32, ONNX FP32, ONNX INT8 ON FF++ & CELEB-DF
    # -------------------------------------------------------------------------
    print("\n--- Part 1: Frame-Level & Video-Level Evaluation (Accuracy, AUC, F1) ---")

    # Load PyTorch models
    eff_pt = DeepfakeDetector("efficientnet_b0", pretrained=False)
    eff_ckpt = Path("outputs/checkpoints/best_efficientnet_b0.pt")
    if not eff_ckpt.exists():
        eff_ckpt = Path("outputs/checkpoints/best_model.pt")
    if eff_ckpt.exists():
        ckpt = torch.load(eff_ckpt, map_location="cpu")
        eff_pt.load_state_dict(ckpt.get("model_state_dict", ckpt))
    eff_pt.eval()

    vit_pt = DeepfakeDetector("vit_tiny_patch16_224", pretrained=False)
    vit_ckpt = Path("outputs/checkpoints/best_vit_tiny_patch16_224.pt")
    if vit_ckpt.exists():
        ckpt = torch.load(vit_ckpt, map_location="cpu")
        vit_pt.load_state_dict(ckpt.get("model_state_dict", ckpt))
    vit_pt.eval()

    # Load ONNX sessions
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 2

    eff_onnx_fp32 = ort.InferenceSession("outputs/onnx/efficientnet_b0_fp32.onnx", sess_options=opts, providers=["CPUExecutionProvider"])
    eff_onnx_int8 = ort.InferenceSession("outputs/onnx/efficientnet_b0_int8.onnx", sess_options=opts, providers=["CPUExecutionProvider"])
    vit_onnx_fp32 = ort.InferenceSession("outputs/onnx/vit_tiny_fp32.onnx", sess_options=opts, providers=["CPUExecutionProvider"])
    vit_onnx_int8 = ort.InferenceSession("outputs/onnx/vit_tiny_int8.onnx", sess_options=opts, providers=["CPUExecutionProvider"])

    # Predict functions
    def predict_pt(model, tensor):
        with torch.no_grad():
            out = model(tensor)
            p = torch.softmax(out, dim=1)[0, 1].item()
            return p

    def predict_ort(session, tensor):
        x = tensor.numpy()
        out = session.run(None, {"input": x})
        logits = out[0]
        exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        p = exp[:, 1] / np.sum(exp, axis=1)
        return float(p[0])

    configs_to_eval = [
        ("EfficientNet-B0", "PyTorch FP32", lambda x: predict_pt(eff_pt, x)),
        ("EfficientNet-B0", "ONNX FP32", lambda x: predict_ort(eff_onnx_fp32, x)),
        ("EfficientNet-B0", "ONNX INT8", lambda x: predict_ort(eff_onnx_int8, x)),
        ("ViT-Tiny", "PyTorch FP32", lambda x: predict_pt(vit_pt, x)),
        ("ViT-Tiny", "ONNX FP32", lambda x: predict_ort(vit_onnx_fp32, x)),
        ("ViT-Tiny", "ONNX INT8", lambda x: predict_ort(vit_onnx_int8, x)),
    ]

    table_rows = []
    for model_name, fmt, pred_fn in configs_to_eval:
        for dataset_name in ["ffpp", "celebdf"]:
            f_met, v_met = evaluate_model_on_dataset(pred_fn, dataset_name, manifest_path=manifest_path, split="test")
            table_rows.append({
                "Model": model_name,
                "Format": fmt,
                "Dataset": dataset_name.upper(),
                "Frame Acc": round(f_met["accuracy"], 4),
                "Frame AUC": round(f_met["auc"], 4),
                "Frame F1": round(f_met["f1"], 4),
                "Video Acc": round(v_met["accuracy"], 4),
                "Video AUC": round(v_met["auc"], 4),
                "Video F1": round(v_met["f1"], 4),
            })

    df_results = pd.DataFrame(table_rows)
    print(df_results.to_string(index=False))

    # -------------------------------------------------------------------------
    # PART 2: INSPECT PRETRAINED WEIGHTS & CHECKPOINTS
    # -------------------------------------------------------------------------
    print("\n--- Part 2: Model Weights & Checkpoint Provenance Verification ---")
    ckpt_dir = Path("outputs/checkpoints")
    print(f"1. Checkpoint directory exists: {ckpt_dir.exists()}")
    ckpts_found = list(ckpt_dir.glob("*.pt")) if ckpt_dir.exists() else []
    print(f"2. Saved checkpoints in {ckpt_dir}: {[c.name for c in ckpts_found]}")

    # Inspect ONNX weights in outputs/onnx/efficientnet_b0_fp32.onnx
    m = onnx.load("outputs/onnx/efficientnet_b0_fp32.onnx")
    conv_stems = [i for i in m.graph.initializer if "conv_stem" in i.name]
    classifiers = [i for i in m.graph.initializer if "classifier" in i.name]
    if conv_stems:
        stem_arr = numpy_helper.to_array(conv_stems[0])
        print(f"3. ONNX EfficientNet conv_stem weight shape: {stem_arr.shape}, mean: {stem_arr.mean():.6f}, std: {stem_arr.std():.6f}")
    if classifiers:
        cls_arr = numpy_helper.to_array(classifiers[0])
        print(f"4. ONNX EfficientNet classifier weight shape: {cls_arr.shape}, mean: {cls_arr.mean():.6f}, std: {cls_arr.std():.6f}")

    # Inspect timm ImageNet weights
    m_imgnet = timm_model = DeepfakeDetector("efficientnet_b0", pretrained=True)
    imgnet_stem = timm_model.backbone.conv_stem.weight.detach().cpu().numpy()
    print(f"5. Timm ImageNet-1k pretrained conv_stem shape: {imgnet_stem.shape}, mean: {imgnet_stem.mean():.6f}, std: {imgnet_stem.std():.6f}")

    # Compare stem weights
    is_stem_imagenet = np.allclose(stem_arr, imgnet_stem, atol=1e-4) if conv_stems else False
    print(f"6. Does exported ONNX conv_stem match ImageNet-1k pretrained weights? {is_stem_imagenet}")

    # -------------------------------------------------------------------------
    # PART 3: 10 IMAGES PYTHON VS BROWSER COMPARISON
    # -------------------------------------------------------------------------
    print("\n--- Part 3: Python vs Browser Pipeline Comparison on 10 Images ---")
    manifest_df = pd.read_csv(manifest_path)
    sample_rows = manifest_df.sample(min(10, len(manifest_df)), random_state=42)

    val_tf = get_val_transforms(image_size=224)
    comparison_rows = []

    for idx, row in sample_rows.iterrows():
        img_path = Path(row["filepath"])
        if not img_path.exists():
            continue

        pil_img = Image.open(img_path).convert("RGB")

        # Python Preprocessing (Torchvision)
        tensor_py = val_tf(pil_img).unsqueeze(0)  # (1, 3, 224, 224)

        # Simulated Browser Preprocessing (preprocessCanvasToCHW exact formula)
        resized_pil = pil_img.resize((224, 224), Image.Resampling.BILINEAR)
        arr_rgba = np.array(resized_pil)
        if arr_rgba.shape[2] == 3:
            # Add alpha
            arr_rgba = np.dstack([arr_rgba, np.full((224, 224), 255, dtype=np.uint8)])

        # Apply exact JS loop
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        js_chw = np.zeros((1, 3, 224, 224), dtype=np.float32)

        for y in range(224):
            for x in range(224):
                r = arr_rgba[y, x, 0] / 255.0
                g = arr_rgba[y, x, 1] / 255.0
                b = arr_rgba[y, x, 2] / 255.0
                js_chw[0, 0, y, x] = (r - mean[0]) / std[0]
                js_chw[0, 1, y, x] = (g - mean[1]) / std[1]
                js_chw[0, 2, y, x] = (b - mean[2]) / std[2]

        input_diff = np.max(np.abs(tensor_py.numpy() - js_chw))

        # Run inference through ONNX models
        py_eff_out = eff_onnx_fp32.run(None, {"input": tensor_py.numpy()})[0][0]
        js_eff_out = eff_onnx_fp32.run(None, {"input": js_chw})[0][0]
        logit_diff = np.max(np.abs(py_eff_out - js_eff_out))

        py_prob = np.exp(py_eff_out[1]) / np.sum(np.exp(py_eff_out))
        js_prob = np.exp(js_eff_out[1]) / np.sum(np.exp(js_eff_out))

        comparison_rows.append({
            "Image": img_path.name[:25],
            "Label": row["label"],
            "Py Input MaxDiff": f"{input_diff:.4e}",
            "Py Logits [0, 1]": f"[{py_eff_out[0]:.3f}, {py_eff_out[1]:.3f}]",
            "JS Logits [0, 1]": f"[{js_eff_out[0]:.3f}, {js_eff_out[1]:.3f}]",
            "Logit MaxDiff": f"{logit_diff:.4e}",
            "Py Prob": f"{py_prob:.4f}",
            "JS Prob": f"{js_prob:.4f}",
        })

    df_comp = pd.DataFrame(comparison_rows)
    print(df_comp.to_string(index=False))


if __name__ == "__main__":
    main()

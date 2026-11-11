"""Test browser inference pipeline parity, output selection, and face handling."""

from pathlib import Path
import json
import subprocess
import numpy as np
import onnxruntime as ort
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parent.parent
EFF_PATH = ROOT / "web/public/models/efficientnet_b0.onnx"
VIT_INT8_PATH = ROOT / "web/public/models/vit_tiny_int8.onnx"
VIT_FP32_PATH = ROOT / "web/public/models/vit_tiny.onnx"
VIT_PATH = VIT_FP32_PATH
REAL_DIR = ROOT / "data/faces/test/real"
FAKE_DIR = ROOT / "data/faces/test/fake"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def test_onnx_output_names_and_shapes():
    """Verify that ONNX models export 2-class logits named 'logits'."""
    assert EFF_PATH.exists(), f"Missing {EFF_PATH}"
    assert VIT_INT8_PATH.exists(), f"Missing {VIT_INT8_PATH}"
    assert VIT_FP32_PATH.exists(), f"Missing {VIT_FP32_PATH}"

    sess_eff = ort.InferenceSession(str(EFF_PATH), providers=["CPUExecutionProvider"])
    sess_vit_i8 = ort.InferenceSession(str(VIT_INT8_PATH), providers=["CPUExecutionProvider"])
    sess_vit_f32 = ort.InferenceSession(str(VIT_FP32_PATH), providers=["CPUExecutionProvider"])

    for name, sess in [("EfficientNet", sess_eff), ("ViT INT8", sess_vit_i8), ("ViT FP32", sess_vit_f32)]:
        out_names = [o.name for o in sess.get_outputs()]
        assert "logits" in out_names, f"'logits' not in {name} outputs: {out_names}"
        logits_out = next(o for o in sess.get_outputs() if o.name == "logits")
        assert logits_out.shape[-1] == 2, f"Expected 2 classes in {name}, got {logits_out.shape}"


def test_browser_preprocessing_and_class_index():
    """Verify class index 1 = FAKE and class index 0 = REAL using balanced test samples."""
    sess_eff = ort.InferenceSession(str(EFF_PATH), providers=["CPUExecutionProvider"])
    sess_vit = ort.InferenceSession(str(VIT_PATH), providers=["CPUExecutionProvider"])

    def load_img(p):
        img = Image.open(p).convert("RGB").resize((224, 224), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        return (arr - MEAN) / STD

    def predict(p):
        x = load_img(p)
        oe = sess_eff.run(["logits"], {"input": x})[0]
        ov = sess_vit.run(["logits"], {"input": x})[0]
        def sm(l):
            e = np.exp(l - l.max(axis=1, keepdims=True))
            return e / e.sum(axis=1, keepdims=True)
        pe = float(sm(oe)[0, 1])
        pv = float(sm(ov)[0, 1])
        return (pe + pv) / 2.0

    fake_samples = sorted(list(FAKE_DIR.glob("*.jpg")))[:10]
    real_samples = sorted(list(REAL_DIR.glob("*.jpg")))[:10]

    fake_preds = [predict(p) for p in fake_samples]
    real_preds = [predict(p) for p in real_samples]

    # Verify that fake samples have higher P(fake) than real samples
    assert np.mean(fake_preds) > 0.70, f"Average P(fake) for fakes is too low: {np.mean(fake_preds):.4f}"
    assert np.mean(real_preds) < 0.30, f"Average P(fake) for reals is too high: {np.mean(real_preds):.4f}"


def test_debug_browser_pipeline_script_runs():
    """Verify that scripts/debug_browser_pipeline.js runs successfully and generates valid results."""
    script_path = ROOT / "scripts/debug_browser_pipeline.js"
    assert script_path.exists(), f"Missing {script_path}"

    cmd = ["node", "--experimental-strip-types", str(script_path)]
    result = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)

    assert result.returncode == 0, f"debug_browser_pipeline.js failed:\n{result.stderr}\n{result.stdout}"

    results_json = ROOT / "outputs/browser_pipeline_debug_results.json"
    assert results_json.exists(), "Debug results JSON was not written"

    with open(results_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["maxDiffEff"] < 1e-4, f"EfficientNet diff too high: {data['maxDiffEff']}"
    assert data["test200"]["accuracy"] >= 0.85, f"200-sample test accuracy below 85%: {data['test200']['accuracy']}"
    assert data["test200"]["auc"] >= 0.90, f"200-sample test AUC below 0.90: {data['test200']['auc']}"


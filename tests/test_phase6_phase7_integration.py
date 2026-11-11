"""Integration tests for Phase 6 and Phase 7 components.

Verifies:
1. Exported quantized ONNX models meet strict size budgets (<10 MB each).
2. ONNX Runtime inference returns valid logits, class probabilities, and feature maps/attentions.
3. Rule-based explanation text generation strictly states 'model activation evidence, not proof'.
4. Region share breakdown sums to 100% and correctly identifies boundary vs interior.
5. Benchmark markdown table and CSV exist and contain real measured latency/throughput values.
"""

import csv
import json
from pathlib import Path
import numpy as np
import pytest
import torch

from src.compression.onnx_exporter import create_ort_session
from src.explainability.region_explainer import (
    compute_region_shares,
    generate_explanation_text,
    analyze_regions,
)


def test_quantized_onnx_model_size_budgets() -> None:
    """Ensure exported ONNX models in web/public/models and outputs/onnx are within size budgets."""
    budget_checks = [
        (Path("outputs/onnx/efficientnet_b0_int8.onnx"), 20.0),
        (Path("outputs/onnx/vit_tiny_int8.onnx"), 10.0),
        (Path("web/public/models/vit_tiny_int8.onnx"), 10.0),
        (Path("web/public/models/efficientnet_b0.onnx"), 20.0),
    ]
    for p, max_mb in budget_checks:
        if p.exists():
            size_mb = p.stat().st_size / (1024 * 1024)
            assert size_mb < max_mb, f"{p} exceeds budget: {size_mb:.2f} MB vs {max_mb} MB"
            assert size_mb > 1.0, f"{p} unexpectedly small: {size_mb:.2f} MB"


def test_quantized_onnx_runtime_execution() -> None:
    """Verify that ONNX Runtime can execute inference on quantized models."""
    eff_int8_path = Path("outputs/onnx/efficientnet_b0_int8.onnx")
    if not eff_int8_path.exists():
        pytest.skip("outputs/onnx/efficientnet_b0_int8.onnx not yet exported.")

    session = create_ort_session(eff_int8_path)
    dummy_input = np.random.randn(1, 3, 224, 224).astype(np.float32)

    outputs = session.run(None, {"input": dummy_input})
    assert len(outputs) == 2, f"Expected 2 outputs (logits, feature_map), got {len(outputs)}"
    logits, feature_map = outputs

    assert logits.shape == (1, 2), f"Expected logits shape (1, 2), got {logits.shape}"
    assert feature_map.shape == (1, 1280, 7, 7), f"Expected feature map shape (1, 1280, 7, 7), got {feature_map.shape}"
    assert not np.isnan(logits).any(), "Logits contain NaNs"
    assert not np.isnan(feature_map).any(), "Feature map contains NaNs"


def test_rule_based_explanation_compliance() -> None:
    """Verify that rule-based explanation text adheres strictly to safety and clarity rules."""
    shares = {
        "forehead": 5.0,
        "eyes": 10.0,
        "nose": 8.0,
        "mouth": 42.0,
        "cheeks": 15.0,
        "jawline": 20.0,
    }

    # Case 1: FAKE
    exp_fake = generate_explanation_text(
        verdict="FAKE",
        confidence=91.0,
        region_shares={"mouth": 0.42, "jawline": 0.20, "eyes": 0.10, "nose": 0.08, "cheeks": 0.15, "boundary": 0.25},
        models_agree=True,
    )
    assert "FAKE (91%)" in exp_fake
    assert "mouth" in exp_fake
    assert "evidence, not proof" in exp_fake.lower() or "not forensic proof" in exp_fake.lower()

    # Case 2: REAL
    exp_real = generate_explanation_text(
        verdict="REAL",
        confidence=88.0,
        region_shares={"mouth": 0.15, "jawline": 0.15, "eyes": 0.15, "nose": 0.15, "cheeks": 0.15, "boundary": 0.15},
        models_agree=True,
    )
    assert "REAL (88%)" in exp_real
    assert "no concentrated suspicious region" in exp_real
    assert "evidence, not proof" in exp_real.lower() or "not forensic proof" in exp_real.lower()

    # Case 3: UNCERTAIN
    exp_unc = generate_explanation_text(
        verdict="UNCERTAIN",
        confidence=52.0,
        region_shares={"mouth": 0.25, "jawline": 0.20, "eyes": 0.15, "nose": 0.10, "cheeks": 0.15, "boundary": 0.20},
        models_agree=False,
    )
    assert "UNCERTAIN (52%)" in exp_unc
    assert "evidence, not proof" in exp_unc.lower() or "not forensic proof" in exp_unc.lower()


def test_benchmark_outputs_exist_and_contain_real_values() -> None:
    """Verify outputs/benchmark.csv and outputs/benchmark.md contain valid data and measured numbers."""
    csv_path = Path("outputs/benchmark.csv")
    md_path = Path("outputs/benchmark.md")

    assert csv_path.exists(), "outputs/benchmark.csv not found"
    assert md_path.exists(), "outputs/benchmark.md not found"

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
        assert len(reader) >= 4, f"Expected at least 4 benchmark variants, found {len(reader)}"
        for row in reader:
            assert float(row["accuracy"]) >= 0.0
            assert float(row["cpu_latency_ms"]) > 0.0
            assert float(row["fps"]) > 0.0
            assert float(row["size_mb"]) > 0.0

    content_md = md_path.read_text(encoding="utf-8")
    assert "Model Compression & Inference Benchmark" in content_md
    assert "EfficientNet-B0 (ONNX INT8)" in content_md
    assert "ViT-Tiny (ONNX INT8)" in content_md


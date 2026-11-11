"""Balanced evaluation of the deployed ONNX models (original, compressed, ensemble)."""
import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, roc_auc_score)

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

VARIANTS = {
    "EfficientNet-B0 (FP32)": "web/public/models/efficientnet_b0.onnx",
    "ViT-Tiny (FP32)": "web/public/models/vit_tiny.onnx",
    "EfficientNet-B0 (INT8)": "outputs/onnx/efficientnet_b0_int8.onnx",
    "ViT-Tiny (INT8)": "outputs/onnx/vit_tiny_int8.onnx",
}


def load_image(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize((224, 224), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return (arr - MEAN) / STD


def prob_fake_batch(sess: ort.InferenceSession, batch_tensors: list[np.ndarray]) -> list[float]:
    x = np.concatenate(batch_tensors, axis=0).astype(np.float32)
    outs = sess.run(None, {sess.get_inputs()[0].name: x})
    logits = next(o for o in outs if o.ndim == 2 and o.shape[1] == 2)
    logits -= np.max(logits, axis=1, keepdims=True)
    e = np.exp(logits)
    probs = e / np.sum(e, axis=1, keepdims=True)
    return probs[:, 1].tolist()


def metrics(name, y, p, size_mb=None, ms=None):
    pred = (np.asarray(p) >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "Model": name,
        "Accuracy": round(float(accuracy_score(y, pred)), 4),
        "Balanced Acc": round(float(balanced_accuracy_score(y, pred)), 4),
        "AUC": round(float(roc_auc_score(y, p)), 4),
        "F1": round(float(f1_score(y, pred)), 4),
        "Real->Fake errors": int(fp),
        "Fake->Real errors": int(fn),
        "Size (MB)": size_mb,
        "Latency (ms)": ms,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/faces/manifest.csv")
    ap.add_argument("--n", type=int, default=2000, help="total images, half real half fake")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", default="outputs/final_eval")
    a = ap.parse_args()

    df = pd.read_csv(a.manifest)
    df = df[df["split"] == "test"]
    half = a.n // 2
    sub = pd.concat([
        df[df["label_idx"] == 0].sample(half, random_state=42),
        df[df["label_idx"] == 1].sample(half, random_state=42),
    ]).reset_index(drop=True)
    y = sub["label_idx"].to_numpy()
    print(f"Evaluating {len(sub)} balanced test images ({half} real, {half} fake)")

    # Preload all preprocessed images into memory once
    print("Preloading and preprocessing test images...")
    t_load = time.time()
    images = [load_image(fp) for fp in sub["filepath"]]
    print(f"Preloaded {len(images)} images in {time.time() - t_load:.2f}s")

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4

    probs, rows = {}, []
    for name, path in VARIANTS.items():
        if not Path(path).exists():
            print("Skipping (file missing):", path)
            continue
        sess = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
        p = []
        t0 = time.time()
        for i in range(0, len(images), a.batch_size):
            batch = images[i : i + a.batch_size]
            p.extend(prob_fake_batch(sess, batch))
        ms = (time.time() - t0) / len(sub) * 1000
        probs[name] = np.array(p)
        size = round(Path(path).stat().st_size / 1e6, 2)
        rows.append(metrics(name, y, probs[name], size, round(ms, 1)))
        print(f"Completed {name} in {time.time() - t0:.1f}s ({rows[-1]['Accuracy']:.4f} acc, {rows[-1]['AUC']:.4f} AUC)")

    # Ensembles
    for tag in ("FP32", "INT8"):
        e, v = f"EfficientNet-B0 ({tag})", f"ViT-Tiny ({tag})"
        if e in probs and v in probs:
            pe = (probs[e] + probs[v]) / 2
            size = sum(r["Size (MB)"] for r in rows if r["Model"] in (e, v))
            ms = sum(r["Latency (ms)"] for r in rows if r["Model"] in (e, v))
            rows.append(metrics(f"Ensemble ({tag})", y, pe, round(size, 2), round(ms, 1)))

    # Deployed hybrid ensemble: EfficientNet FP32 + ViT INT8
    e, v = "EfficientNet-B0 (FP32)", "ViT-Tiny (INT8)"
    if e in probs and v in probs:
        pe = (probs[e] + probs[v]) / 2
        size = sum(r["Size (MB)"] for r in rows if r["Model"] in (e, v))
        ms = sum(r["Latency (ms)"] for r in rows if r["Model"] in (e, v))
        rows.append(metrics("Ensemble (EffNet FP32 + ViT INT8) - deployed", y, pe, round(size, 2), round(ms, 1)))

    res = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out + ".csv", index=False)
    Path(a.out + ".md").write_text(res.to_markdown(index=False), encoding="utf-8")
    print("\n" + res.to_markdown(index=False))
    print("\nSaved:", a.out + ".csv", "and", a.out + ".md")


if __name__ == "__main__":
    main()

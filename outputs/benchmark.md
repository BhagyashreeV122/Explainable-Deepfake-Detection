# Model Compression & Inference Benchmark

| Variant | Accuracy | AUC | Size (MB) | CPU Latency (ms) | FPS | Deletion AUC (↓) | Insertion AUC (↑) |
|---|---|---|---|---|---|---|---|
| **EfficientNet-B0 (PyTorch FP32)** | 0.9400 | 0.5000 | 46.36 MB | 26.7 ms | 37.5 | 0.5749 | 0.3080 |
| **EfficientNet-B0 (ONNX FP32)** | 0.9400 | 0.5000 | 15.28 MB | 13.3 ms | 75.1 | 0.5749 | 0.3080 |
| **EfficientNet-B0 (ONNX INT8)** | 0.9267 | 0.5000 | 4.12 MB | 125.4 ms | 8.0 | 0.5749 | 0.3080 |
| **ViT-Tiny (PyTorch FP32)** | 0.8200 | 0.5000 | 63.42 MB | 24.9 ms | 40.1 | 0.8191 | 0.2091 |
| **ViT-Tiny (ONNX FP32)** | 0.8200 | 0.5000 | 21.15 MB | 27.2 ms | 36.8 | 0.8191 | 0.2091 |
| **ViT-Tiny (ONNX INT8)** | 0.8300 | 0.5000 | 5.63 MB | 17.6 ms | 56.8 | 0.8191 | 0.2091 |
| **Pruned ViT-Tiny (ONNX INT8)** | 0.9667 | 0.5000 | 4.78 MB | 21.8 ms | 45.8 | 0.8191 | 0.2091 |
| **Ensemble (ONNX INT8 Dual-Backbone)** | 0.9267 | 0.5000 | 9.75 MB | 143.0 ms | 7.0 | 0.6970 | 0.2586 |

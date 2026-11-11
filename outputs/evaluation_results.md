# Comprehensive Multi-Engine Evaluation Results

- **Manifest**: data/faces/manifest.csv
- **Protocols**: In-Dataset (FF++, Celeb-DF) & Cross-Dataset (FF++ -> Celeb-DF)
- **Engines**: PyTorch FP32, ONNX FP32, ONNX INT8
- **Video Aggregation**: Median of per-frame probabilities

| model | engine_format | evaluation_protocol | test_dataset | frame_accuracy | frame_auc | frame_f1 | video_accuracy | video_auc | video_f1 | num_frames | num_videos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| efficientnet_b0 | PyTorch FP32 | FF++ Test (In-Dataset) | ffpp | 0.5799 | 0.6005 | 0.6592 | 0.7111 | 0.613 | 0.8182 | 288 | 180 |
| efficientnet_b0 | ONNX FP32 | FF++ Test (In-Dataset) | ffpp | 0.5104 | 0.4763 | 0.6536 | 0.7556 | 0.4763 | 0.8581 | 288 | 180 |
| efficientnet_b0 | ONNX INT8 | FF++ Test (In-Dataset) | ffpp | 0.5833 | 0.6007 | 0.6629 | 0.7167 | 0.6142 | 0.8223 | 288 | 180 |
| efficientnet_b0 | PyTorch FP32 | Celeb-DF Test (In-Dataset) | celebdf | 0.521 | 0.6513 | 0.6607 | 0.5167 | 0.6717 | 0.6667 | 238 | 120 |
| efficientnet_b0 | ONNX FP32 | Celeb-DF Test (In-Dataset) | celebdf | 0.5084 | 0.493 | 0.6667 | 0.5167 | 0.4944 | 0.6742 | 238 | 120 |
| efficientnet_b0 | ONNX INT8 | Celeb-DF Test (In-Dataset) | celebdf | 0.521 | 0.6516 | 0.6607 | 0.5167 | 0.6714 | 0.6667 | 238 | 120 |
| efficientnet_b0 | PyTorch FP32 | Cross-Dataset (FF++ -> Celeb-DF) | celebdf | 0.521 | 0.6513 | 0.6607 | 0.5167 | 0.6717 | 0.6667 | 238 | 120 |
| efficientnet_b0 | ONNX FP32 | Cross-Dataset (FF++ -> Celeb-DF) | celebdf | 0.5084 | 0.493 | 0.6667 | 0.5167 | 0.4944 | 0.6742 | 238 | 120 |
| efficientnet_b0 | ONNX INT8 | Cross-Dataset (FF++ -> Celeb-DF) | celebdf | 0.521 | 0.6516 | 0.6607 | 0.5167 | 0.6714 | 0.6667 | 238 | 120 |
| vit_tiny_patch16_224 | PyTorch FP32 | FF++ Test (In-Dataset) | ffpp | 0.5 | 0.5063 | 0.027 | 0.2111 | 0.5085 | 0.0274 | 288 | 180 |
| vit_tiny_patch16_224 | ONNX FP32 | FF++ Test (In-Dataset) | ffpp | 0.5035 | 0.5 | 0.4066 | 0.4056 | 0.4969 | 0.478 | 288 | 180 |
| vit_tiny_patch16_224 | ONNX INT8 | FF++ Test (In-Dataset) | ffpp | 0.5 | 0.468 | 0.027 | 0.2111 | 0.4691 | 0.0274 | 288 | 180 |
| vit_tiny_patch16_224 | PyTorch FP32 | Celeb-DF Test (In-Dataset) | celebdf | 0.5 | 0.5284 | 0.0 | 0.5 | 0.5314 | 0.0 | 238 | 120 |
| vit_tiny_patch16_224 | ONNX FP32 | Celeb-DF Test (In-Dataset) | celebdf | 0.3739 | 0.3554 | 0.0745 | 0.3833 | 0.3461 | 0.075 | 238 | 120 |
| vit_tiny_patch16_224 | ONNX INT8 | Celeb-DF Test (In-Dataset) | celebdf | 0.5 | 0.5115 | 0.0 | 0.5 | 0.5228 | 0.0 | 238 | 120 |
| vit_tiny_patch16_224 | PyTorch FP32 | Cross-Dataset (FF++ -> Celeb-DF) | celebdf | 0.5 | 0.5284 | 0.0 | 0.5 | 0.5314 | 0.0 | 238 | 120 |
| vit_tiny_patch16_224 | ONNX FP32 | Cross-Dataset (FF++ -> Celeb-DF) | celebdf | 0.3739 | 0.3554 | 0.0745 | 0.3833 | 0.3461 | 0.075 | 238 | 120 |
| vit_tiny_patch16_224 | ONNX INT8 | Cross-Dataset (FF++ -> Celeb-DF) | celebdf | 0.5 | 0.5115 | 0.0 | 0.5 | 0.5228 | 0.0 | 238 | 120 |

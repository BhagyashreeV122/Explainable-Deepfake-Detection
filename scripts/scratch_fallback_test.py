"""Simulate faceDetection.ts fallback crop on 224x224 test crops."""
import os
from PIL import Image
import numpy as np
import onnxruntime as ort

sess_eff = ort.InferenceSession('web/public/models/efficientnet_b0.onnx', providers=['CPUExecutionProvider'])
sess_vit = ort.InferenceSession('web/public/models/vit_tiny_int8.onnx', providers=['CPUExecutionProvider'])
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def infer(img):
    arr = np.array(img.convert('RGB'), dtype=np.float32) / 255.0
    arr_norm = (arr - MEAN) / STD
    chw = arr_norm.transpose(2, 0, 1)[None]
    o_e = sess_eff.run(None, {'input': chw}); l_e = o_e[0][0]
    o_v = sess_vit.run(None, {'input': chw}); l_v = o_v[0][0]
    def sm(l):
        e = np.exp(l - l.max())
        return float(e[1] / e.sum())
    return sm(l_e), sm(l_v)

fake_dir = 'data/faces/test/fake'
real_dir = 'data/faces/test/real'

print("=" * 100)
print("  SIMULATING faceDetection.ts FALLBACK CROP (central 80% -> resize 224x224)")
print("  Applied to already-224x224 face crops. Shows how fallback changes verdicts.")
print("=" * 100)

for dirpath, label in [(fake_dir, 'fake'), (real_dir, 'real')]:
    files = sorted(f for f in os.listdir(dirpath) if f.endswith('.jpg'))[:8]
    print(f"\n--- {label.upper()} ---")
    flips = 0
    for fname in files:
        path_img = os.path.join(dirpath, fname)
        img = Image.open(path_img).convert('RGB')

        # Original: feed 224x224 directly (correct behavior)
        pe_orig, pv_orig = infer(img)
        ens_orig = (pe_orig + pv_orig) / 2
        v_orig = 'FAKE' if ens_orig >= 0.5 else 'REAL'

        # Fallback crop: ctx.drawImage(source, cx, cy, size, size, 0,0,224,224)
        # size = 0.8 * 224 = 179.2 (canvas rounds to nearest)
        # cx = cy = (224 - 179.2) / 2 = 22.4
        margin_size = 0.8 * 224   # 179.2
        cx = (224 - margin_size) / 2  # 22.4
        img_fallback = img.crop(
            (round(cx), round(cx), round(cx + margin_size), round(cx + margin_size))
        ).resize((224, 224), Image.BILINEAR)
        pe_fb, pv_fb = infer(img_fallback)
        ens_fb = (pe_fb + pv_fb) / 2
        v_fb = 'FAKE' if ens_fb >= 0.5 else 'REAL'

        flip = v_orig != v_fb
        if flip:
            flips += 1
        note = '*** FLIP ***' if flip else 'same'
        print(f"  {fname[:45]:<47} orig={v_orig}({ens_orig:.3f})  fallback={v_fb}({ens_fb:.3f})  {note}")
    print(f"  Flips: {flips}/{len(files)}")


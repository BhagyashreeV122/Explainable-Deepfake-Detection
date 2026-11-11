"""Quick accuracy check on FaceSwap vs CelebDF fake test crops."""
import os, numpy as np
from PIL import Image
import onnxruntime as ort

sess_e = ort.InferenceSession('web/public/models/efficientnet_b0.onnx', providers=['CPUExecutionProvider'])
sess_v = ort.InferenceSession('web/public/models/vit_tiny_int8.onnx', providers=['CPUExecutionProvider'])
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def infer(img_path):
    img = Image.open(img_path).convert('RGB')
    arr = np.array(img, dtype=np.float32) / 255.0
    chw = ((arr - MEAN) / STD).transpose(2, 0, 1)[None]
    le = sess_e.run(None, {'input': chw})[0][0]
    lv = sess_v.run(None, {'input': chw})[0][0]
    def sm(l): e = np.exp(l - l.max()); return float(e[1] / e.sum())
    return sm(le), sm(lv)

fake_dir = 'data/faces/test/fake'
files = sorted(f for f in os.listdir(fake_dir) if f.endswith('.jpg'))

by_type = {'celebdf': [], 'ffpp_FaceSwap': [], 'ffpp_other': []}
for f in files[:500]:  # sample 500
    pe, pv = infer(os.path.join(fake_dir, f))
    ens = (pe + pv) / 2
    correct = ens >= 0.5
    if f.startswith('celebdf'):
        by_type['celebdf'].append(correct)
    elif 'FaceSwap' in f:
        by_type['ffpp_FaceSwap'].append(correct)
    else:
        by_type['ffpp_other'].append(correct)

for k, v in by_type.items():
    if v:
        print(f"{k}: {sum(v)}/{len(v)} = {sum(v)/len(v)*100:.1f}% correct")


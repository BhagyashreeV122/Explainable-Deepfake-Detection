/**
 * scripts/compare_three_models.js
 * --------------------------------
 * Direct model evaluation on 50 real and 50 fake crops from data/faces/test.
 * Evaluates:
 *   1. EfficientNet-B0 FP32 (web/public/models/efficientnet_b0.onnx)
 *   2. ViT-Tiny INT8        (web/public/models/vit_tiny_int8.onnx)
 *   3. ViT-Tiny FP32        (web/public/models/vit_tiny.onnx)
 *
 * Uses the SAME preprocessing and inference code as web/src/lib/inference.ts.
 * Compares against Python pipeline on the exact same crops.
 */

import { createRequire } from "module";
import path from "path";
import fs from "fs";
import { pathToFileURL } from "url";
import { execSync } from "child_process";

const require = createRequire(import.meta.url);
const ROOT = path.resolve(".");
const NODE_MOD = path.join(ROOT, "scripts/node_env/node_modules");

const ort = require(path.join(NODE_MOD, "onnxruntime-node"));
const sharp = require(path.join(NODE_MOD, "sharp"));

// Import directly from inference.ts
const inferenceModPath = pathToFileURL(path.join(ROOT, "web/src/lib/inference.ts")).href;
const { preprocessRGBToCHW, softmaxBinary } = await import(inferenceModPath);

const EFF_PATH = path.join(ROOT, "web/public/models/efficientnet_b0.onnx");
const VIT_INT8_PATH = path.join(ROOT, "web/public/models/vit_tiny_int8.onnx");
const VIT_FP32_PATH = path.join(ROOT, "web/public/models/vit_tiny.onnx");

const REAL_DIR = path.join(ROOT, "data/faces/test/real");
const FAKE_DIR = path.join(ROOT, "data/faces/test/fake");

async function main() {
  console.log("Loading models in Node...");
  const sessEff = await ort.InferenceSession.create(EFF_PATH, { executionProviders: ["cpu"] });
  const sessVitInt8 = await ort.InferenceSession.create(VIT_INT8_PATH, { executionProviders: ["cpu"] });
  const sessVitFp32 = await ort.InferenceSession.create(VIT_FP32_PATH, { executionProviders: ["cpu"] });
  console.log("Models loaded.\n");

  const realFiles = fs.readdirSync(REAL_DIR).filter(f => /\.(jpg|jpeg|png)$/i.test(f)).sort().slice(0, 50);
  const fakeFiles = fs.readdirSync(FAKE_DIR).filter(f => /\.(jpg|jpeg|png)$/i.test(f)).sort().slice(0, 50);

  const images = [
    ...realFiles.map(f => ({ path: path.join(REAL_DIR, f), label: 0, file: f })),
    ...fakeFiles.map(f => ({ path: path.join(FAKE_DIR, f), label: 1, file: f })),
  ];

  console.log(`Evaluating ${images.length} images (50 Real, 50 Fake) in Python...`);
  const tmpJson = path.join(ROOT, "outputs/temp_compare_paths.json");
  fs.mkdirSync(path.dirname(tmpJson), { recursive: true });
  fs.writeFileSync(tmpJson, JSON.stringify(images.map(img => img.path)), "utf8");

  const pyScript = path.join(ROOT, "scripts/temp_py_compare.py");
  const pyCode = `import json, onnxruntime as ort, numpy as np
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

s_eff = ort.InferenceSession(r"${EFF_PATH.replace(/\\/g, "/")}", providers=["CPUExecutionProvider"])
s_vit_int8 = ort.InferenceSession(r"${VIT_INT8_PATH.replace(/\\/g, "/")}", providers=["CPUExecutionProvider"])
s_vit_fp32 = ort.InferenceSession(r"${VIT_FP32_PATH.replace(/\\/g, "/")}", providers=["CPUExecutionProvider"])

def load_img(p):
    img = Image.open(p).convert("RGB").resize((224, 224), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return (arr - MEAN) / STD

def softmax2(logits):
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return (e / e.sum(axis=1, keepdims=True))

with open(r"${tmpJson.replace(/\\/g, "/")}", "r", encoding="utf-8") as f:
    paths = json.load(f)

res = []
for p in paths:
    x = load_img(p)
    oe = s_eff.run(["logits"], {"input": x})[0]
    ovi = s_vit_int8.run(["logits"], {"input": x})[0]
    ovf = s_vit_fp32.run(["logits"], {"input": x})[0]
    res.append({
        "py_eff": float(softmax2(oe)[0, 1]),
        "py_vit_int8": float(softmax2(ovi)[0, 1]),
        "py_vit_fp32": float(softmax2(ovf)[0, 1]),
    })
print(json.dumps(res))
`;
  fs.writeFileSync(pyScript, pyCode, "utf8");

  const pyOut = execSync(`.\\venv\\Scripts\\python.exe "${pyScript}"`, {
    cwd: ROOT,
    encoding: "utf8",
    maxBuffer: 20 * 1024 * 1024,
  });
  const pyData = JSON.parse(pyOut.trim());
  try { fs.unlinkSync(tmpJson); fs.unlinkSync(pyScript); } catch {}

  console.log("Evaluating in Node (using inference.ts preprocessing & inference)...");

  let correctEff = 0, correctVitInt8 = 0, correctVitFp32 = 0;
  let pyCorrectEff = 0, pyCorrectVitInt8 = 0, pyCorrectVitFp32 = 0;
  let correctEnsInt8 = 0, correctEnsFp32 = 0;

  let maxDiffEff = 0, maxDiffVitInt8 = 0, maxDiffVitFp32 = 0;

  console.log("\n" + "=".repeat(120));
  console.log("True File".padEnd(42) + " | Node: Eff    ViT(I8) ViT(F32)| Py:   Eff    ViT(I8) ViT(F32)| Δeff     Δvit(I8)   Δvit(F32)");
  console.log("-".repeat(120));

  for (let i = 0; i < images.length; i++) {
    const img = images[i];
    const py = pyData[i];

    // Node preprocessing via sharp + preprocessRGBToCHW
    const { data } = await sharp(img.path)
      .resize(224, 224, { kernel: "linear" })
      .toColourspace("srgb")
      .raw()
      .toBuffer({ resolveWithObject: true });

    const chw = preprocessRGBToCHW(data, false);
    const tensor = new ort.Tensor("float32", chw, [1, 3, 224, 224]);

    const outEff = await sessEff.run({ input: tensor });
    const outVitInt8 = await sessVitInt8.run({ input: tensor });
    const outVitFp32 = await sessVitFp32.run({ input: tensor });

    // Output by NAME 'logits'
    const lEff = Array.from(outEff["logits"].data).slice(0, 2);
    const lVitInt8 = Array.from(outVitInt8["logits"].data).slice(0, 2);
    const lVitFp32 = Array.from(outVitFp32["logits"].data).slice(0, 2);

    const pEff = softmaxBinary(lEff)[1];
    const pVitInt8 = softmaxBinary(lVitInt8)[1];
    const pVitFp32 = softmaxBinary(lVitFp32)[1];

    const dEff = Math.abs(pEff - py.py_eff);
    const dVitInt8 = Math.abs(pVitInt8 - py.py_vit_int8);
    const dVitFp32 = Math.abs(pVitFp32 - py.py_vit_fp32);

    maxDiffEff = Math.max(maxDiffEff, dEff);
    maxDiffVitInt8 = Math.max(maxDiffVitInt8, dVitInt8);
    maxDiffVitFp32 = Math.max(maxDiffVitFp32, dVitFp32);

    if ((pEff >= 0.5) === (img.label === 1)) correctEff++;
    if ((pVitInt8 >= 0.5) === (img.label === 1)) correctVitInt8++;
    if ((pVitFp32 >= 0.5) === (img.label === 1)) correctVitFp32++;

    if ((py.py_eff >= 0.5) === (img.label === 1)) pyCorrectEff++;
    if ((py.py_vit_int8 >= 0.5) === (img.label === 1)) pyCorrectVitInt8++;
    if ((py.py_vit_fp32 >= 0.5) === (img.label === 1)) pyCorrectVitFp32++;

    const pEnsInt8 = (pEff + pVitInt8) / 2.0;
    const pEnsFp32 = (pEff + pVitFp32) / 2.0;
    if ((pEnsInt8 >= 0.5) === (img.label === 1)) correctEnsInt8++;
    if ((pEnsFp32 >= 0.5) === (img.label === 1)) correctEnsFp32++;

    if (i < 20 || i >= 80) { // print first 20 and last 20 rows
      const lbl = img.label === 1 ? "[FAKE]" : "[REAL]";
      const fName = img.file.length > 33 ? img.file.slice(0, 30) + "..." : img.file.padEnd(33);
      console.log(
        `${lbl.padEnd(7)} ${fName} | ` +
        `${pEff.toFixed(4)} ${pVitInt8.toFixed(4)} ${pVitFp32.toFixed(4)} | ` +
        `${py.py_eff.toFixed(4)} ${py.py_vit_int8.toFixed(4)} ${py.py_vit_fp32.toFixed(4)} | ` +
        `${dEff.toFixed(6)} ${dVitInt8.toFixed(6)} ${dVitFp32.toFixed(6)}`
      );
    } else if (i === 20) {
      console.log("... [rows 21-80 omitted for brevity] ...");
    }
  }

  console.log("=".repeat(120));
  console.log("\nACCURACY SUMMARY (100 crops: 50 Real, 50 Fake):");
  console.log(`  EfficientNet-B0 FP32 : Node = ${correctEff}/100 (${correctEff}%) | Python = ${pyCorrectEff}/100 (${pyCorrectEff}%) | Max |Δp| = ${maxDiffEff.toFixed(6)}`);
  console.log(`  ViT-Tiny INT8        : Node = ${correctVitInt8}/100 (${correctVitInt8}%) | Python = ${pyCorrectVitInt8}/100 (${pyCorrectVitInt8}%) | Max |Δp| = ${maxDiffVitInt8.toFixed(6)}`);
  console.log(`  ViT-Tiny FP32        : Node = ${correctVitFp32}/100 (${correctVitFp32}%) | Python = ${pyCorrectVitFp32}/100 (${pyCorrectVitFp32}%) | Max |Δp| = ${maxDiffVitFp32.toFixed(6)}`);
  console.log(`\nENSEMBLE ACCURACY:`);
  console.log(`  Ensemble (EffNet FP32 + ViT INT8) : ${correctEnsInt8}/100 (${correctEnsInt8}%)`);
  console.log(`  Ensemble (EffNet FP32 + ViT FP32) : ${correctEnsFp32}/100 (${correctEnsFp32}%)`);

  fs.writeFileSync(
    path.join(ROOT, "outputs/compare_three_models_results.json"),
    JSON.stringify({
      eff: { node: correctEff, py: pyCorrectEff, maxDiff: maxDiffEff },
      vitInt8: { node: correctVitInt8, py: pyCorrectVitInt8, maxDiff: maxDiffVitInt8 },
      vitFp32: { node: correctVitFp32, py: pyCorrectVitFp32, maxDiff: maxDiffVitFp32 },
      ensInt8: correctEnsInt8,
      ensFp32: correctEnsFp32,
    }, null, 2)
  );
}

main().catch(err => { console.error("FATAL:", err); process.exit(1); });


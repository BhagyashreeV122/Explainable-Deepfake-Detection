
/**
 * scripts/browser_parity_node.js
 * --------------------------------
 * Node.js implementation of the browser preprocessing + ONNX inference pipeline.
 * Uses the same logic as web/src/lib/inference.ts (ImageNet normalise, CHW, softmax).
 * Reads the 20 parity images, runs EfficientNet FP32 + ViT INT8, and prints probs.
 *
 * Usage:
 *   node scripts/browser_parity_node.js
 *
 * Requires:
 *   - onnxruntime-node  (npm install onnxruntime-node --prefix scripts/node_env)
 *   - sharp             (npm install sharp       --prefix scripts/node_env)
 */

const path = require("path");
const fs = require("fs");

const ROOT = path.join(__dirname, "..");

// Try to load onnxruntime-node
let ort;
try {
  ort = require(path.join(ROOT, "scripts/node_env/node_modules/onnxruntime-node"));
} catch (e) {
  console.error("onnxruntime-node not found. Run:");
  console.error("  node scripts/browser_parity_node.js --install");
  process.exit(1);
}

// Try to load sharp
let sharp;
try {
  sharp = require(path.join(ROOT, "scripts/node_env/node_modules/sharp"));
} catch (e) {
  console.error("sharp not found. Run:");
  console.error("  node scripts/browser_parity_node.js --install");
  process.exit(1);
}

const EFF_PATH = path.join(ROOT, "web/public/models/efficientnet_b0.onnx");
const VIT_PATH = path.join(ROOT, "web/public/models/vit_tiny_int8.onnx");

const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

/** Resize image to 224x224 RGB, return Float32Array [1,3,224,224] */
async function preprocess(imgPath) {
  const { data } = await sharp(imgPath)
    .resize(224, 224, { kernel: "linear" })
    .raw()
    .toBuffer({ resolveWithObject: true });

  // data is a Buffer of uint8 RGB pixels (224*224*3)
  const chw = new Float32Array(3 * 224 * 224);
  const planeSize = 224 * 224;
  for (let i = 0; i < planeSize; i++) {
    const r = data[i * 3] / 255.0;
    const g = data[i * 3 + 1] / 255.0;
    const b = data[i * 3 + 2] / 255.0;
    chw[i] = (r - MEAN[0]) / STD[0];
    chw[planeSize + i] = (g - MEAN[1]) / STD[1];
    chw[2 * planeSize + i] = (b - MEAN[2]) / STD[2];
  }
  return chw;
}

function softmaxP1(logits) {
  const max = Math.max(logits[0], logits[1]);
  const e0 = Math.exp(logits[0] - max);
  const e1 = Math.exp(logits[1] - max);
  return e1 / (e0 + e1);
}

async function runSession(sess, chw) {
  const tensor = new ort.Tensor("float32", chw, [1, 3, 224, 224]);
  const output = await sess.run({ input: tensor });
  const logitsTensor = output["logits"];
  if (!logitsTensor) throw new Error("No 'logits' output from model");
  return [logitsTensor.data[0], logitsTensor.data[1]];
}

async function main() {
  // ── Read the 20 parity filepaths from the Python CSV ──────────────────────
  const csvPath = path.join(ROOT, "outputs/parity_python_probs.csv");
  if (!fs.existsSync(csvPath)) {
    console.error("Run scripts/browser_parity_test.py first to generate parity_python_probs.csv");
    process.exit(1);
  }

  const lines = fs.readFileSync(csvPath, "utf8").trim().split("\n");
  const header = lines[0].split(",");
  const filepathIdx = header.indexOf("filepath");
  const labelIdx = header.indexOf("label");
  const pyEffIdx = header.indexOf("p_eff");
  const pyVitIdx = header.indexOf("p_vit");
  const pyEnsIdx = header.indexOf("p_ens");

  const rows = lines.slice(1).map(l => {
    const cols = l.split(",");
    return {
      filepath: cols[filepathIdx],
      label: cols[labelIdx],
      py_p_eff: parseFloat(cols[pyEffIdx]),
      py_p_vit: parseFloat(cols[pyVitIdx]),
      py_p_ens: parseFloat(cols[pyEnsIdx]),
    };
  });

  // ── Load ONNX sessions ─────────────────────────────────────────────────────
  console.log("Loading ONNX models…");
  const sessEff = await ort.InferenceSession.create(EFF_PATH, {
    executionProviders: ["cpu"],
    graphOptimizationLevel: "all",
  });
  const sessVit = await ort.InferenceSession.create(VIT_PATH, {
    executionProviders: ["cpu"],
    graphOptimizationLevel: "all",
  });
  console.log(`  EfficientNet FP32 : ${path.basename(EFF_PATH)}`);
  console.log(`  ViT-Tiny INT8     : ${path.basename(VIT_PATH)}`);

  // ── Parity comparison ──────────────────────────────────────────────────────
  console.log("\n" + "=".repeat(100));
  console.log("  PYTHON vs NODE PARITY — 20 test images");
  console.log("=".repeat(100));
  console.log(
    "Label  py_eff   nd_eff    Δeff  |  py_vit   nd_vit    Δvit  |  py_ens   nd_ens    Δens"
  );
  console.log("-".repeat(100));

  let maxDiff = 0;
  const diffs = [];

  for (const row of rows) {
    const imgPath = path.join(ROOT, row.filepath);
    if (!fs.existsSync(imgPath)) {
      console.warn(`  MISSING: ${imgPath}`);
      continue;
    }

    const chw = await preprocess(imgPath);

    const logitsEff = await runSession(sessEff, chw);
    const logitsVit = await runSession(sessVit, chw);

    const nd_p_eff = softmaxP1(logitsEff);
    const nd_p_vit = softmaxP1(logitsVit);
    const nd_p_ens = (nd_p_eff + nd_p_vit) / 2.0;

    const dEff = Math.abs(nd_p_eff - row.py_p_eff);
    const dVit = Math.abs(nd_p_vit - row.py_p_vit);
    const dEns = Math.abs(nd_p_ens - row.py_p_ens);
    maxDiff = Math.max(maxDiff, dEff, dVit, dEns);
    diffs.push({ dEff, dVit, dEns });

    const flag = dEns > 0.01 ? " ← MISMATCH" : "";
    console.log(
      `${row.label.padEnd(5)} ${row.py_p_eff.toFixed(5).padStart(8)} ${nd_p_eff.toFixed(5).padStart(8)} ${dEff.toFixed(5).padStart(7)} | ` +
      `${row.py_p_vit.toFixed(5).padStart(8)} ${nd_p_vit.toFixed(5).padStart(8)} ${dVit.toFixed(5).padStart(7)} | ` +
      `${row.py_p_ens.toFixed(5).padStart(8)} ${nd_p_ens.toFixed(5).padStart(8)} ${dEns.toFixed(5).padStart(7)}${flag}`
    );
  }

  const avgDiff = diffs.reduce((s, d) => s + d.dEns, 0) / diffs.length;

  console.log("=".repeat(100));
  console.log(`Max difference (any prob, any image): ${maxDiff.toFixed(6)}`);
  console.log(`Mean |Δens|:                          ${avgDiff.toFixed(6)}`);
  if (maxDiff < 1e-3) {
    console.log("✓ PARITY PASS: max diff < 0.001 — Python and Node pipelines agree.");
  } else if (maxDiff < 0.01) {
    console.log("⚠ NEAR PARITY: max diff < 0.01 — small numerical difference (likely resize interpolation).");
  } else {
    console.log("✗ PARITY FAIL: max diff >= 0.01 — preprocessing mismatch. Investigate!");
  }
  console.log("=".repeat(100));
}

main().catch(err => { console.error(err); process.exit(1); });


/**
 * scripts/browser_accuracy_200.js
 * ---------------------------------
 * Run the browser-mirror pipeline (onnxruntime-web WASM or onnxruntime-node)
 * on 200 balanced test crops and report accuracy, AUC, confusion matrix.
 *
 * Usage:
 *   node scripts/browser_accuracy_200.js [--wasm] [--n 200]
 *
 * Default uses onnxruntime-node (CPU). Pass --wasm to use onnxruntime-web WASM.
 */
"use strict";

const path  = require("path");
const fs    = require("fs");
const ROOT  = path.join(__dirname, "..");
const NODE_MOD = path.join(__dirname, "node_env/node_modules");
const sharp = require(path.join(NODE_MOD, "sharp"));

const useWasm = process.argv.includes("--wasm");
const nTotal  = parseInt(
  (process.argv.find(a => a.startsWith("--n=")) || "--n=200").split("=")[1]
) || (process.argv.indexOf("--n") !== -1 ? parseInt(process.argv[process.argv.indexOf("--n") + 1]) : 200);

let ort;
if (useWasm) {
  ort = require(path.join(NODE_MOD, "onnxruntime-web"));
  console.log("Backend: onnxruntime-web WASM (mirrors browser)");
} else {
  ort = require(path.join(NODE_MOD, "onnxruntime-node"));
  console.log("Backend: onnxruntime-node CPU");
}

const EFF_PATH  = path.join(ROOT, "web/public/models/efficientnet_b0.onnx");
const VIT_PATH  = path.join(ROOT, "web/public/models/vit_tiny_int8.onnx");
const REAL_DIR  = path.join(ROOT, "data/faces/test/real");
const FAKE_DIR  = path.join(ROOT, "data/faces/test/fake");
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];

async function preprocess(imgPath) {
  const { data } = await sharp(imgPath)
    .resize(224, 224, { kernel: "linear" })
    .toColourspace("srgb")
    .raw()
    .toBuffer({ resolveWithObject: true });
  const chw = new Float32Array(3 * 224 * 224);
  const P = 224 * 224;
  for (let i = 0; i < P; i++) {
    chw[i]     = (data[i * 3    ] / 255 - MEAN[0]) / STD[0];
    chw[P + i] = (data[i * 3 + 1] / 255 - MEAN[1]) / STD[1];
    chw[2*P+i] = (data[i * 3 + 2] / 255 - MEAN[2]) / STD[2];
  }
  return chw;
}

function softmax2(logits) {
  const max = Math.max(logits[0], logits[1]);
  const e0 = Math.exp(logits[0] - max), e1 = Math.exp(logits[1] - max);
  return e1 / (e0 + e1);
}

function makeTensor(chw) {
  return new ort.Tensor("float32", new Float32Array(chw), [1, 3, 224, 224]);
}

function collectImages(dir, n) {
  return fs.readdirSync(dir)
    .filter(f => /\.(jpg|jpeg|png)$/i.test(f))
    .sort()
    .slice(0, n)
    .map(f => path.join(dir, f));
}

// Simple AUC via Mann-Whitney (works for small N)
function computeAUC(labels, probs) {
  const pos = probs.filter((_, i) => labels[i] === 1);
  const neg = probs.filter((_, i) => labels[i] === 0);
  if (!pos.length || !neg.length) return 0.5;
  let wins = 0;
  for (const p of pos) for (const n of neg) {
    if (p > n) wins++; else if (p === n) wins += 0.5;
  }
  return wins / (pos.length * neg.length);
}

async function main() {
  const nEach = nTotal / 2;
  console.log(`\nLoading models...`);
  const sessEff = await ort.InferenceSession.create(EFF_PATH, {
    executionProviders: [useWasm ? "wasm" : "cpu"],
    graphOptimizationLevel: "all",
  });
  const sessVit = await ort.InferenceSession.create(VIT_PATH, {
    executionProviders: [useWasm ? "wasm" : "cpu"],
    graphOptimizationLevel: "all",
  });
  console.log(`Models loaded. EfficientNet outputs: ${sessEff.outputNames}, ViT outputs: ${sessVit.outputNames}`);

  const realPaths = collectImages(REAL_DIR, nEach);
  const fakePaths = collectImages(FAKE_DIR, nEach);
  console.log(`Testing ${realPaths.length} real + ${fakePaths.length} fake images...\n`);

  const labels = [], probs = [];
  let tp = 0, fp = 0, tn = 0, fn = 0;
  let done = 0;

  const allImages = [
    ...realPaths.map(p => ({ p, label: 0 })),
    ...fakePaths.map(p => ({ p, label: 1 })),
  ];

  for (const { p: imgPath, label } of allImages) {
    const chw = await preprocess(imgPath);
    const oEff = await sessEff.run({ input: makeTensor(chw) });
    const oVit = await sessVit.run({ input: makeTensor(chw) });

    // Mirror inference.ts: access by name 'logits', slice(0,2)
    const lEff = Array.from(oEff["logits"].data).slice(0, 2);
    const lVit = Array.from(oVit["logits"].data).slice(0, 2);

    // Check for NaN/Inf
    if (!isFinite(lEff[0]) || !isFinite(lEff[1]) || !isFinite(lVit[0]) || !isFinite(lVit[1])) {
      console.warn(`  NaN/Inf logits for ${path.basename(imgPath)}: eff=${lEff} vit=${lVit}`);
    }

    const pEff = softmax2(lEff);
    const pVit = softmax2(lVit);
    const pEns = (pEff + pVit) / 2;
    const verdict = pEns >= 0.5 ? 1 : 0;

    labels.push(label);
    probs.push(pEns);

    if (label === 1 && verdict === 1) tp++;
    else if (label === 1 && verdict === 0) fn++;
    else if (label === 0 && verdict === 0) tn++;
    else fp++;

    done++;
    if (done % 20 === 0) process.stdout.write(`  ${done}/${allImages.length}...\r`);
  }

  const correct = tp + tn;
  const acc = correct / allImages.length;
  const auc = computeAUC(labels, probs);

  console.log(`\n${"=".repeat(70)}`);
  console.log(`  BROWSER PIPELINE ACCURACY — ${useWasm ? "WASM" : "CPU"} backend, ${allImages.length} images`);
  console.log(`${"=".repeat(70)}`);
  console.log(`Overall accuracy : ${correct}/${allImages.length} = ${(acc * 100).toFixed(1)}%`);
  console.log(`AUC              : ${auc.toFixed(4)}`);
  console.log(`\nConfusion matrix:`);
  console.log(`  True  Positives (fake→FAKE) : ${tp}`);
  console.log(`  False Negatives (fake→REAL) : ${fn}  ← ${(fn / (tp + fn) * 100).toFixed(1)}% of fakes misclassified`);
  console.log(`  True  Negatives (real→REAL) : ${tn}`);
  console.log(`  False Positives (real→FAKE) : ${fp}  ← ${(fp / (tn + fp) * 100).toFixed(1)}% of reals misclassified`);
  console.log(`  Real accuracy: ${tn}/${tn + fp} = ${(tn / (tn + fp) * 100).toFixed(1)}%`);
  console.log(`  Fake accuracy: ${tp}/${tp + fn} = ${(tp / (tp + fn) * 100).toFixed(1)}%`);
  console.log(`${"=".repeat(70)}`);

  // Save CSV
  const outPath = path.join(ROOT, `outputs/browser_accuracy_200_${useWasm ? "wasm" : "cpu"}.csv`);
  const csvLines = ["label,p_ens,verdict"];
  for (let i = 0; i < labels.length; i++) {
    csvLines.push(`${labels[i]},${probs[i].toFixed(6)},${probs[i] >= 0.5 ? 1 : 0}`);
  }
  fs.writeFileSync(outPath, csvLines.join("\n"), "utf8");
  console.log(`Saved: ${outPath}`);
}

main().catch(err => { console.error("FATAL:", err); process.exit(1); });


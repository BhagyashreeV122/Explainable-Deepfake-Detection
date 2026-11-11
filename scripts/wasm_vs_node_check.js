/**
 * scripts/wasm_vs_node_check.js
 * Compare onnxruntime-web WASM output vs onnxruntime-node CPU output
 * on 5 fake test images to find any numerical divergence.
 */
"use strict";
const path = require("path");
const fs   = require("fs");
const ROOT = "c:\\Users\\ashna\\Downloads\\reva university\\seventh semester\\RIO\\Explainable-Deepfake-Detection-main";
const NODE_MOD = path.join(ROOT, "scripts/node_env/node_modules");
const ortWeb  = require(path.join(NODE_MOD, "onnxruntime-web"));
const ortNode = require(path.join(NODE_MOD, "onnxruntime-node"));
const sharp   = require(path.join(NODE_MOD, "sharp"));
const EFF_PATH = path.join(ROOT, "web/public/models/efficientnet_b0.onnx");
const VIT_PATH = path.join(ROOT, "web/public/models/vit_tiny_int8.onnx");
const FAKE_DIR = path.join(ROOT, "data/faces/test/fake");
const REAL_DIR = path.join(ROOT, "data/faces/test/real");
const MEAN=[0.485,0.456,0.406], STD=[0.229,0.224,0.225];

async function preprocess(imgPath) {
  const {data}=await sharp(imgPath).resize(224,224,{kernel:"linear"}).raw().toBuffer({resolveWithObject:true});
  const chw=new Float32Array(3*224*224), P=224*224;
  for(let i=0;i<P;i++){
    chw[i]=(data[i*3]/255-MEAN[0])/STD[0];
    chw[P+i]=(data[i*3+1]/255-MEAN[1])/STD[1];
    chw[2*P+i]=(data[i*3+2]/255-MEAN[2])/STD[2];
  }
  return chw;
}
function softmax2(l){const m=Math.max(l[0],l[1]),e0=Math.exp(l[0]-m),e1=Math.exp(l[1]-m);return e1/(e0+e1);}

async function main() {
  console.log("Loading WASM sessions...");
  const effWasm = await ortWeb.InferenceSession.create(EFF_PATH, {executionProviders:["wasm"]});
  const vitWasm = await ortWeb.InferenceSession.create(VIT_PATH, {executionProviders:["wasm"]});
  console.log("Loading Node sessions...");
  const effNode = await ortNode.InferenceSession.create(EFF_PATH, {executionProviders:["cpu"]});
  const vitNode = await ortNode.InferenceSession.create(VIT_PATH, {executionProviders:["cpu"]});
  console.log("All sessions loaded.\n");

  const fakeFiles = fs.readdirSync(FAKE_DIR).filter(f=>/\.(jpg|jpeg|png)$/i.test(f)).sort().slice(0,5);
  const realFiles = fs.readdirSync(REAL_DIR).filter(f=>/\.(jpg|jpeg|png)$/i.test(f)).sort().slice(0,5);
  const all = [
    ...fakeFiles.map(f=>({path:path.join(FAKE_DIR,f),label:"fake"})),
    ...realFiles.map(f=>({path:path.join(REAL_DIR,f),label:"real"})),
  ];

  console.log("file".padEnd(55),"wasm_eff wasm_vit wasm_ens | node_eff node_vit node_ens | wasm_v node_v agree?");
  console.log("-".repeat(130));
  let maxDelta = 0;
  for (const {path:imgPath, label} of all) {
    const chw = await preprocess(imgPath);
    const tW_eff = new ortWeb.Tensor("float32", new Float32Array(chw), [1,3,224,224]);
    const tW_vit = new ortWeb.Tensor("float32", new Float32Array(chw), [1,3,224,224]);
    const tN_eff = new ortNode.Tensor("float32", new Float32Array(chw), [1,3,224,224]);
    const tN_vit = new ortNode.Tensor("float32", new Float32Array(chw), [1,3,224,224]);
    const oW_eff = await effWasm.run({input:tW_eff});
    const oW_vit = await vitWasm.run({input:tW_vit});
    const oN_eff = await effNode.run({input:tN_eff});
    const oN_vit = await vitNode.run({input:tN_vit});
    const lW_e=Array.from(oW_eff.logits.data).slice(0,2), lW_v=Array.from(oW_vit.logits.data).slice(0,2);
    const lN_e=Array.from(oN_eff.logits.data).slice(0,2), lN_v=Array.from(oN_vit.logits.data).slice(0,2);
    const pWe=softmax2(lW_e), pWv=softmax2(lW_v), ensW=(pWe+pWv)/2;
    const pNe=softmax2(lN_e), pNv=softmax2(lN_v), ensN=(pNe+pNv)/2;
    const delta = Math.abs(ensW-ensN);
    maxDelta = Math.max(maxDelta, delta);
    const agree = Math.abs(ensW-0.5)*Math.sign(0.5-ensW) === Math.abs(ensN-0.5)*Math.sign(0.5-ensN) ? "YES" : "DISAGREE!!!";
    const verdictAgree = (ensW>=0.5)===(ensN>=0.5) ? "same" : "DIFFER";
    console.log(
      `[${label}] ${path.basename(imgPath).substring(0,50).padEnd(52)}`,
      pWe.toFixed(4), pWv.toFixed(4), ensW.toFixed(4), "|",
      pNe.toFixed(4), pNv.toFixed(4), ensN.toFixed(4), "|",
      (ensW>=0.5?"FAKE":"REAL").padEnd(5), (ensN>=0.5?"FAKE":"REAL"), verdictAgree,
      delta>0.01 ? ` delta=${delta.toFixed(4)} MISMATCH` : ``
    );
  }
  console.log("-".repeat(130));
  console.log("Max |delta_ens|:", maxDelta.toFixed(6));
}
main().catch(e=>{console.error("FATAL:",e.message);process.exit(1);});


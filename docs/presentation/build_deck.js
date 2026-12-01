// ccml project deck: 10 slides, format follows the Group 19 reference deck.
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const bs = require("react-icons/bs");
const { applyTheme } = require(process.env.SKILL + "/scripts/apply_theme.js");

const REPO = "/home/user/custom-cuda-kernel-library-for-ml-operators";
const PLOTS = REPO + "/results/sm_75/plots/";
const OUT = process.argv[2] || "ccml_presentation.pptx";

const HEX = {
  ink: "101418", navy: "0F2A4A", blue: "1D4F91", muted: "5A6370", soft: "6B7480",
  line: "E1E4E8", card: "F4F6F8", tint: "E8EEF6", green: "1E7A4C", red: "B42318",
  redTint: "FBEAE8", greenTint: "E6F2EC", white: "FFFFFF",
};
const THEME = {
  name: "ccml",
  headFontFace: "Public Sans",
  bodyFontFace: "Public Sans",
  colors: {
    dk1: HEX.ink, lt1: HEX.white, dk2: HEX.navy, lt2: HEX.card,
    accent1: HEX.blue, accent2: HEX.muted, accent3: HEX.line, accent4: HEX.green,
    accent5: HEX.red, accent6: HEX.tint, hlink: HEX.blue, folHlink: HEX.navy,
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5, as in the reference
pres.title = "Custom CUDA Kernel Library for Common ML Operators";
pres.author = "Siddhesh Chaudhari, Shishir Chandanshiv, Om Chavan, Arya Deshmukh, Atharv Dhole";
pres.company = "Vishwakarma Institute of Technology, Pune";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const COL = {
  ink: C.text1, navy: C.text2, white: C.background1, card: C.background2,
  blue: C.accent1, muted: C.accent2, line: C.accent3, green: C.accent4, red: C.accent5, tint: C.accent6,
};
const W = 13.333, M = 0.75, CW = W - 2 * M;
const FOOT = "ccml · Custom CUDA Kernel Library · Dept. of AI&DS, VIT Pune";

// ---------------- layouts ----------------
const footerObjs = [
  { text: { text: FOOT, options: { x: M, y: 6.95, w: 8, h: 0.25, fontSize: 10, color: COL.muted, margin: 0, valign: "middle" } } },
];
pres.defineSlideMaster({
  title: "TITLE",
  background: { color: HEX.white },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 1.65, w: CW, h: 1.5, fontSize: 40, bold: true, color: COL.ink, align: "left", valign: "top", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: M, y: 3.3, w: CW, h: 0.5, fontSize: 22, color: COL.blue, align: "left", valign: "top", margin: 0 }, text: "" } },
    ...footerObjs,
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.white },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.5, w: CW, h: 0.55, fontSize: 28, bold: true, color: COL.ink, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: M, y: 1.08, w: CW, h: 0.4, fontSize: 18, color: COL.muted, align: "left", valign: "middle", margin: 0 }, text: "" } },
    ...footerObjs,
  ],
});

// ---------------- helpers ----------------
let nObj = 0;
const nm = (s) => `${s}-${++nObj}`;
function txt(slide, text, o) {
  slide.addText(text, Object.assign({ isTextBox: true, margin: 0, fontSize: 14, color: COL.ink, valign: "top", objectName: nm("text") }, o));
}
function card(slide, x, y, w, h, o = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, Object.assign({
    x, y, w, h, rectRadius: 0.08, fill: { color: COL.white }, line: { color: COL.line, width: 1 }, objectName: nm("card"),
  }, o));
}
function box(slide, x, y, w, h, fill, o = {}) {
  slide.addShape(pres.shapes.RECTANGLE, Object.assign({ x, y, w, h, fill: { color: fill }, line: { color: fill, width: 0.5 }, objectName: nm("box") }, o));
}
function arrow(slide, x1, y1, x2, y2, color = COL.muted, o = {}) {
  const flipH = x2 < x1, flipV = y2 < y1;
  slide.addShape(pres.shapes.LINE, Object.assign({
    x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), flipH, flipV,
    line: { color, width: 1.5, endArrowType: "triangle" }, objectName: nm("arrow"),
  }, o));
}
function numBadge(slide, x, y, n, fill = COL.navy) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: 0.34, h: 0.34, fill: { color: fill }, line: { color: fill }, objectName: nm("badge") });
  txt(slide, String(n), { x, y, w: 0.34, h: 0.34, fontSize: 12, bold: true, color: COL.white, align: "center", valign: "middle" });
}
function takeaway(slide, text, y = 6.32) {
  txt(slide, text, { x: M, y, w: CW, h: 0.4, fontSize: 16, color: COL.blue, valign: "middle" });
}
async function icon(Comp, hex, px = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + hex, size: px }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}
let pageNo = 0;
function pageNum(s) {
  pageNo += 1;
  txt(s, `${pageNo} / 10`, { x: 11.08, y: 6.95, w: 1.5, h: 0.25, fontSize: 10, color: COL.soft, align: "right", valign: "middle" });
}
function content(title, subtitle, section) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  pageNum(s);
  s.addText(title, { placeholder: "title" });
  s.addText(subtitle, { placeholder: "subtitle" });
  return s;
}
const CHART_BASE = () => ({
  catAxisLabelColor: HEX.muted, valAxisLabelColor: HEX.muted, catAxisLabelFontSize: 11, valAxisLabelFontSize: 10,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  valGridLine: { color: HEX.line, size: 0.5 }, catGridLine: { style: "none" },
  catAxisLineColor: HEX.line, valAxisLineShow: false,
  dataLabelFontSize: 11, dataLabelColor: HEX.ink, titleColor: HEX.ink, titleFontSize: 13,
});

(async () => {
  const ic = {
    gpu: await icon(bs.BsGpuCard, HEX.navy), laptop: await icon(bs.BsLaptop, HEX.navy),
    code: await icon(bs.BsCodeSlash, HEX.navy), stack: await icon(bs.BsStack, HEX.navy),
    search: await icon(bs.BsSearch, HEX.navy), cpu: await icon(bs.BsCpu, HEX.navy),
    check: await icon(bs.BsCheckCircleFill, HEX.green), x: await icon(bs.BsXCircleFill, HEX.red),
    dash: await icon(bs.BsDashCircleFill, HEX.muted),
  };

  // =============== 1. Title ===============
  pres.addSection({ title: "Introduction" });
  {
    const s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Introduction" });
    pageNum(s);
    // motif: a short ladder of rungs, the last one reached (matches the reference's block chain)
    for (let i = 0; i < 4; i++) {
      const x = 0.75 + i * 0.75;
      s.addShape(pres.shapes.RECTANGLE, { x, y: 0.85, w: 0.45, h: 0.45, fill: { color: i === 3 ? COL.navy : COL.white }, line: { color: COL.navy, width: 1.5 }, objectName: nm("motif") });
      if (i < 3) s.addShape(pres.shapes.LINE, { x: x + 0.45, y: 1.075, w: 0.3, h: 0, line: { color: COL.navy, width: 1.5 }, objectName: nm("motif-link") });
    }
    s.addText("Custom CUDA Kernel Library\nfor Common ML Operators", { placeholder: "title" });
    s.addText("Beating the vendor where inference lives: shape-specialized and fused kernels", { placeholder: "subtitle" });
    s.addShape(pres.shapes.LINE, { x: M, y: 4.5, w: CW, h: 0, line: { color: COL.line, width: 1 }, objectName: nm("rule") });
    const lab = { fontSize: 12, color: COL.muted };
    txt(s, "Project guide", Object.assign({ x: M, y: 4.68, w: 3.6, h: 0.28 }, lab));
    txt(s, "College", Object.assign({ x: 4.85, y: 4.68, w: 2.4, h: 0.28 }, lab));
    txt(s, "Members", Object.assign({ x: 7.75, y: 4.68, w: 4.83, h: 0.28 }, lab));
    s.addShape(pres.shapes.LINE, { x: 4.55, y: 4.68, w: 0, h: 1.57, line: { color: COL.line, width: 1 }, objectName: nm("rule") });
    s.addShape(pres.shapes.LINE, { x: 7.45, y: 4.68, w: 0, h: 1.57, line: { color: COL.line, width: 1 }, objectName: nm("rule") });
    txt(s, "Prof. Minal Y. Barhate", { x: M, y: 5.0, w: 3.65, h: 0.5, fontSize: 22, bold: true, color: COL.blue });
    txt(s, "Dept. of AI&DS", { x: M, y: 5.5, w: 3.65, h: 0.35, fontSize: 14, color: COL.muted });
    txt(s, "VIT Pune", { x: 4.85, y: 5.0, w: 2.4, h: 0.5, fontSize: 28, bold: true, color: COL.ink });
    txt(s, "Vishwakarma Institute\nof Technology", { x: 4.85, y: 5.5, w: 2.5, h: 0.6, fontSize: 12, color: COL.muted });
    const names = [["Siddhesh Chaudhari", "Shishir Chandanshiv", "Om Chavan"], ["Arya Deshmukh", "Atharv Dhole"]];
    names.forEach((col, ci) => col.forEach((n, ri) => {
      const x = ci === 0 ? 7.75 : 10.3, y = 5.0 + ri * 0.42;
      txt(s, n, { x, y, w: 2.4, h: 0.4, fontSize: 14, valign: "middle" });
      if (ri < col.length - 1) s.addShape(pres.shapes.LINE, { x, y: y + 0.42, w: 2.28, h: 0, line: { color: COL.line, width: 0.75 }, objectName: nm("rule") });
    }));
    s.addNotes("Good morning. Every time a language model writes a word, the GPU runs the same three kinds of kernels: matrix multiplication, layer normalization and softmax. Those kernels usually come from NVIDIA's libraries, which are tuned for the average shape. Our question was simple: can hand-written CUDA kernels beat those vendor libraries on the shapes that inference actually runs, and if so, exactly which optimization buys the speed? Our project, ccml, answers that with measured data on a Tesla T4. We are Siddhesh Chaudhari, Shishir Chandanshiv, Om Chavan, Arya Deshmukh and Atharv Dhole, from the Department of AI and Data Science at VIT Pune, guided by Prof. Minal Barhate.");
  }

  // =============== 2. Introduction ===============
  {
    const s = content("Introduction: Three Operators Run Every Transformer", "Each generated token runs the same short chain of GEMM, layer norm and softmax kernels.", "Introduction");
    // transformer block flow
    card(s, M, 1.75, 8.2, 2.25, { fill: { color: COL.card }, line: { color: COL.card } });
    txt(s, "One transformer block, as the GPU sees it", { x: 0.95, y: 1.88, w: 6, h: 0.3, fontSize: 12, color: COL.muted });
    const flow = [
      ["LayerNorm", "LN"], ["QKV\nGEMM", "G"], ["Softmax\n(scale+mask)", "S"], ["Out-proj\nGEMM", "G"],
      ["Residual +\nLayerNorm", "LN"], ["FFN-up\nGEMM, GELU", "G"], ["FFN-down\nGEMM", "G"],
    ];
    const fill = { G: COL.navy, LN: COL.blue, S: COL.green };
    const bw = 0.98, gap = 0.15, x0 = 0.95, fy = 2.42;
    flow.forEach(([t, k], i) => {
      const x = x0 + i * (bw + gap);
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: fy, w: bw, h: 0.9, rectRadius: 0.06, fill: { color: fill[k] }, line: { color: fill[k] }, objectName: nm("flow") });
      txt(s, t, { x, y: fy, w: bw, h: 0.9, fontSize: 10, bold: true, color: COL.white, align: "center", valign: "middle" });
      if (i < flow.length - 1) arrow(s, x + bw + 0.01, fy + 0.45, x + bw + gap - 0.01, fy + 0.45, COL.muted);
    });
    // legend
    [["GEMM", COL.navy], ["Layer norm", COL.blue], ["Softmax (scale + mask)", COL.green]].forEach(([t, c], i) => {
      const x = 0.95 + i * 1.7;
      s.addShape(pres.shapes.RECTANGLE, { x, y: 3.55, w: 0.18, h: 0.18, fill: { color: c }, line: { color: c }, objectName: nm("legend") });
      txt(s, t, { x: x + 0.26, y: 3.5, w: 2.0, h: 0.3, fontSize: 11, color: COL.muted, valign: "middle" });
    });
    // why it matters
    const why = [
      ["Decode is skinny", "While generating text, each GEMM multiplies just 1–16 rows by a large weight matrix."],
      ["Memory-bound rows", "Layer norm and softmax are limited by DRAM bandwidth, not arithmetic."],
      ["Too many kernels", "Residual add, bias, scale and mask each run as a separate kernel and DRAM pass."],
    ];
    why.forEach(([h, b], i) => {
      const x = M + i * 2.8;
      numBadge(s, x, 4.3, i + 1);
      txt(s, h, { x: x + 0.45, y: 4.28, w: 2.25, h: 0.4, fontSize: 15, bold: true, valign: "middle" });
      txt(s, b, { x: x + 0.45, y: 4.72, w: 2.25, h: 1.2, fontSize: 13, color: COL.muted });
    });
    // what we built
    card(s, 9.2, 1.75, 3.38, 4.25);
    txt(s, "What we built: ccml", { x: 9.45, y: 1.92, w: 3, h: 0.35, fontSize: 15, bold: true });
    const stats = [["22", "kernel algorithms"], ["3", "dtypes: FP32, FP16, BF16"], ["146", "shapes from GPT-2, BERT, Llama-1B"], ["6", "baselines incl. cuBLAS, cuDNN, torch.compile"]];
    stats.forEach(([n, l], i) => {
      const y = 2.4 + i * 0.88;
      txt(s, n, { x: 9.45, y, w: 1.0, h: 0.6, fontSize: 32, bold: true, color: COL.navy, valign: "middle" });
      txt(s, l, { x: 10.5, y, w: 1.95, h: 0.6, fontSize: 12, color: COL.muted, valign: "middle" });
    });
    takeaway(s, "Speed up these three operators on the shapes inference runs, and every token gets cheaper.");
    s.addNotes("A transformer block is a fixed chain: layer norm, a GEMM that produces queries, keys and values, a scaled and masked softmax, another GEMM, a residual add with layer norm, and two feed-forward GEMMs. Three facts make this chain interesting. First, during decoding each GEMM has only one to sixteen rows, so it looks nothing like the large square matrices vendor libraries are tuned for. Second, layer norm and softmax are limited by memory bandwidth, not arithmetic. Third, frameworks run the small elementwise steps, the residual add, bias, scale and mask, as separate kernels, and each one reads and writes DRAM again. ccml is our answer: 22 kernel algorithms in three data types, tested on 146 real model shapes against six baselines.");
  }

  // =============== 3. Problem statement ===============
  {
    const s = content("Problem Statement", "General-purpose kernels waste the GPU on the exact shapes inference runs most.", "Introduction");
    // Problem A: idle SMs
    card(s, M, 1.75, 5.85, 3.0);
    txt(s, "A. Decode GEMM leaves the GPU idle", { x: 0.95, y: 1.9, w: 5.5, h: 0.35, fontSize: 15, bold: true });
    const drawSMs = (x, y, lit, label, sub, color) => {
      for (let i = 0; i < 40; i++) {
        const r = Math.floor(i / 10), c = i % 10;
        const on = i < lit;
        s.addShape(pres.shapes.RECTANGLE, { x: x + c * 0.235, y: y + r * 0.235, w: 0.19, h: 0.19, fill: { color: on ? color : COL.card }, line: { color: on ? color : COL.line, width: 0.5 }, objectName: nm("sm") });
      }
      txt(s, label, { x, y: y + 1.0, w: 2.4, h: 0.3, fontSize: 13, bold: true });
      txt(s, sub, { x, y: y + 1.3, w: 2.5, h: 0.3, fontSize: 12, color: COL.muted });
    };
    drawSMs(0.95, 2.45, 7, "Library default", "Few thread blocks for M = 1", COL.red);
    drawSMs(3.65, 2.45, 40, "Split-K (ccml)", "K split across all 40 SMs", COL.green);
    txt(s, "Nsight Compute: active warps rise from 8.3% to 17.4% of peak with split-K. (SM squares are illustrative.)", { x: 0.95, y: 4.15, w: 5.5, h: 0.5, fontSize: 11, color: COL.soft });
    // Problem B: unfused chain
    card(s, 6.85, 1.75, 5.73, 3.0);
    txt(s, "B. Unfused row-wise chains repeat DRAM trips", { x: 7.05, y: 1.9, w: 5.4, h: 0.35, fontSize: 15, bold: true });
    const k3 = ["scale", "mask", "softmax"];
    k3.forEach((k, i) => {
      const x = 7.05 + i * 1.8;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 2.5, w: 1.15, h: 0.5, rectRadius: 0.05, fill: { color: COL.tint }, line: { color: COL.blue, width: 1 }, objectName: nm("k") });
      txt(s, k, { x, y: 2.5, w: 1.15, h: 0.5, fontSize: 12, align: "center", valign: "middle", color: COL.navy });
      if (i < 2) {
        txt(s, "DRAM", { x: x + 1.2, y: 2.58, w: 0.55, h: 0.34, fontSize: 10, bold: true, color: COL.red, align: "center", valign: "middle" });
      }
    });
    txt(s, "Framework: 3 kernels, each intermediate round-trips DRAM", { x: 7.05, y: 3.08, w: 5.4, h: 0.3, fontSize: 12, color: COL.muted });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 7.05, y: 3.55, w: 5.3, h: 0.5, rectRadius: 0.05, fill: { color: COL.navy }, line: { color: COL.navy }, objectName: nm("k") });
    txt(s, "softmax(α·x + mask) in one kernel", { x: 7.05, y: 3.55, w: 5.3, h: 0.5, fontSize: 13, bold: true, color: COL.white, align: "center", valign: "middle" });
    txt(s, "Fused: one read, one write. Same idea for residual + bias + layer norm.", { x: 7.05, y: 4.13, w: 5.4, h: 0.3, fontSize: 12, color: COL.muted });
    // statement
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: M, y: 4.95, w: CW, h: 1.2, rectRadius: 0.08, fill: { color: COL.navy }, line: { color: COL.navy }, objectName: nm("statement") });
    txt(s, [
      { text: "Problem statement. ", options: { bold: true } },
      { text: "Build CUDA kernels for GEMM, layer norm and softmax that beat vendor and compiler baselines on real transformer shapes, " },
      { text: "prove every result correct before timing it, and attribute every gain to one optimization and its hardware mechanism.", options: { bold: true } },
    ], { x: 1.0, y: 5.05, w: CW - 0.5, h: 1.0, fontSize: 16, color: COL.white, valign: "middle" });
    takeaway(s, "RQ1: where can hand-written kernels win?   RQ2: which optimization produces each gain, and why?");
    s.addNotes("We found two concrete problems. On the left: during decoding a GEMM has a single row. The library launches only a handful of thread blocks, so most of the T4's 40 streaming multiprocessors sit idle; the squares here are illustrative, but the profiler confirms it: with split-K the fraction of active warps doubles from 8.3 to 17.4 percent. On the right: a framework computes a masked softmax as three kernels, scale, mask and softmax, and each writes its result to DRAM only for the next to read it back. A fused kernel does it in one pass. Our problem statement is to build kernels that win on these shapes, to prove each result correct before we time it, and to attribute every gain to a single optimization. That gives our two research questions.");
  }

  // =============== 4. Gaps in literature ===============
  pres.addSection({ title: "Background" });
  {
    const s = content("Gaps in Current Implementations (Literature)", "Each existing approach solves part of the problem; none attributes and verifies every gain.", "Background");
    const head = (t) => ({ text: t, options: { bold: true, color: HEX.white, fill: { color: HEX.navy }, fontSize: 13, valign: "middle" } });
    const cell = (t, o = {}) => ({ text: t, options: Object.assign({ fontSize: 12, color: HEX.ink, valign: "middle" }, o) });
    const rows = [
      [head("Approach"), head("Examples"), head("What it does well"), head("Gap we address")],
      [cell("Vendor libraries", { bold: true }), cell("cuBLAS, cuBLASLt, cuDNN"), cell("Near-peak on large, regular shapes"), cell("Heuristics tuned for the average shape; little parallelism when M ≤ 16", { color: HEX.red })],
      [cell("Kernel compilers", { bold: true }), cell("Triton, torch.compile (Inductor)"), cell("Automatic fusion of elementwise chains"), cell("Gains are not attributed to individual optimizations or mechanisms", { color: HEX.red })],
      [cell("Hand-fused inference systems", { bold: true }), cell("DeepSpeed-Inference, TurboTransformers"), cell("Large end-to-end speedups"), cell("Report end-to-end only; no shape-by-shape, CI-gated comparison", { color: HEX.red })],
      [cell("Algorithm papers", { bold: true }), cell("Welford, online softmax, FlashAttention, split-K"), cell("Stable single-pass algorithms"), cell("One operator at a time, one dtype, one shape family", { color: HEX.red })],
      [cell("Benchmarking practice", { bold: true }), cell("Hoefler & Belli; roofline model"), cell("Rules for honest reporting"), cell("Rarely applied: no correctness gate per timed row, clocks unrecorded", { color: HEX.red })],
    ];
    s.addTable(rows, { x: M, y: 1.75, w: 8.3, colW: [1.75, 2.05, 1.95, 2.55], border: { type: "solid", color: HEX.line, pt: 0.75 }, fill: { color: HEX.white }, margin: [0.06, 0.08, 0.06, 0.08], rowH: [0.42, 0.66, 0.66, 0.66, 0.66, 0.66], fontFace: "Public Sans", objectName: nm("gaps") });
    card(s, 9.3, 1.75, 3.28, 4.4, { fill: { color: COL.card }, line: { color: COL.card } });
    txt(s, "What ccml adds", { x: 9.5, y: 1.9, w: 3, h: 0.35, fontSize: 16, bold: true });
    const adds = [
      ["All three operators", "complete ladders in FP32, FP16, BF16"],
      ["Per-optimization attribution", "hypothesis first, Nsight Compute evidence after"],
      ["Gated, CI-based wins", "float64 check before timing; non-overlapping 95% CIs"],
      ["Six baselines at once", "vendor, framework and compiler on the same GPU"],
      ["Real-model validation", "GPT-2 small, with overhead attributed"],
    ];
    adds.forEach(([h, b], i) => {
      const y = 2.38 + i * 0.74;
      s.addImage({ data: ic.check, x: 9.5, y: y + 0.03, w: 0.26, h: 0.26, objectName: nm("ic") });
      txt(s, h, { x: 9.86, y, w: 2.6, h: 0.3, fontSize: 13, bold: true });
      txt(s, b, { x: 9.86, y: y + 0.3, w: 2.6, h: 0.4, fontSize: 11, color: COL.muted });
    });
    txt(s, "Volkov & Demmel SC'08 · Milakov & Gimelshein 2018 · Dao et al. NeurIPS'22 · Tillet et al. MAPL'19 · Ansel et al. ASPLOS'24 · Aminabadi et al. SC'22 · Fang et al. PPoPP'21 · Osama et al. PPoPP'23 · Hoefler & Belli SC'15", { x: M, y: 5.78, w: 8.3, h: 0.4, fontSize: 10, color: COL.soft });
    takeaway(s, "The gap is not a faster kernel alone, but a verified, attributed answer to where custom kernels pay off.");
    s.addNotes("Here is where existing work stands. Vendor libraries like cuBLAS and cuDNN are excellent on large regular shapes but are tuned for the average case. Compilers like Triton and torch.compile fuse automatically, but they don't tell you which optimization produced the speed. Inference systems such as DeepSpeed-Inference and TurboTransformers hand-fuse kernels and report big end-to-end speedups, but not shape-by-shape and not with confidence intervals. Algorithm papers like online softmax and FlashAttention solve one operator at a time. And the benchmarking literature gives rules, like checking correctness and recording clocks, that are rarely all applied. ccml combines these: all three operators, attribution per optimization, a correctness gate, confidence-interval wins against six baselines, and validation in a real model.");
  }

  // =============== 5. Methodology ===============
  pres.addSection({ title: "Method" });
  {
    const s = content("Methodology", "One optimization per step: hypothesis first, correctness gate, hardware evidence, then timing.", "Method");
    card(s, M, 1.7, CW, 2.25, { fill: { color: COL.card }, line: { color: COL.card } });
    const nodes = [
      ["146 target\nshapes", 0], ["float64\nreference", 0], ["Naive kernel\n3 dtypes", 0], ["Hypothesis\nwritten first", 1],
      ["One change\n(new algo)", 1], ["Correct?\n+ sanitizer", 2], ["Nsight\nCompute", 1], ["T4 timing\n6 baselines", 1],
    ];
    const nw = 1.25, ng = 0.21, nx0 = 0.95, ny = 2.0;
    nodes.forEach(([t, kind], i) => {
      const x = nx0 + i * (nw + ng);
      if (kind === 2) {
        s.addShape(pres.shapes.DIAMOND, { x: x - 0.05, y: ny - 0.12, w: nw + 0.1, h: 0.95, fill: { color: HEX.white }, line: { color: COL.blue, width: 1.25 }, objectName: nm("node") });
        txt(s, t, { x, y: ny - 0.12, w: nw, h: 0.95, fontSize: 11, bold: true, color: COL.navy, align: "center", valign: "middle" });
      } else {
        const f = kind === 1 ? COL.navy : COL.white;
        s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: ny, w: nw, h: 0.72, rectRadius: 0.06, fill: { color: f }, line: { color: COL.navy, width: 1 }, objectName: nm("node") });
        txt(s, t, { x, y: ny, w: nw, h: 0.72, fontSize: 11, bold: true, color: kind === 1 ? COL.white : COL.navy, align: "center", valign: "middle" });
      }
      if (i < nodes.length - 1) arrow(s, x + nw + 0.02, ny + 0.36, x + nw + ng - 0.02, ny + 0.36);
    });
    // second row: verdict -> outputs
    const r2y = 3.1;
    const out = [["Verdict logged:\nkept or reverted", 1], ["Measured\nAUTO table", 0], ["C ABI\nlibccml", 0], ["PyTorch\nextension", 0], ["GPT-2\npatch_model()", 0]];
    const ox = (i) => 11.18 - i * (nw + ng);
    out.forEach(([t, kind], i) => {
      const x = ox(i);
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: r2y, w: nw, h: 0.65, rectRadius: 0.06, fill: { color: kind ? COL.navy : HEX.greenTint ? COL.white : COL.white }, line: { color: kind ? COL.navy : COL.green, width: 1 }, objectName: nm("node") });
      txt(s, t, { x, y: r2y, w: nw, h: 0.65, fontSize: 11, bold: true, color: kind ? COL.white : COL.green, align: "center", valign: "middle" });
      if (i < out.length - 1) arrow(s, x - 0.02, r2y + 0.325, x - ng + 0.02, r2y + 0.325);
    });
    const lastX = nx0 + 7 * (nw + ng);
    arrow(s, lastX + nw / 2, ny + 0.72, lastX + nw / 2, r2y, COL.muted);
    txt(s, "fail: no timing", { x: nx0 + 5 * (nw + ng) - 0.1, y: 2.84, w: 1.5, h: 0.22, fontSize: 10, bold: true, color: COL.red, align: "center" });
    txt(s, "↺  each kept change starts the next rung", { x: 0.95, y: 3.25, w: 3.4, h: 0.35, fontSize: 11, bold: true, color: COL.blue, valign: "middle" });
    // protocol cards
    const proto = [
      ["Correctness gate", "Every row checked against a float64 reference. Tolerances: FP32 1e-5, FP16 1e-3/1e-2, BF16 1e-2/5e-2, √K for GEMM. Failing rows are never timed."],
      ["Timing", "CUDA events, 20 warmups, 100–200 interleaved iterations. Median, p10/p90 and bootstrap 95% CI. NVML logs clock, temperature and throttle per row."],
      ["Win rule", "Win only if CI_hi(ccml) < CI_lo(baseline). Headline GEMM wins must also survive clock normalization: t' = t × f_base / f_ccml."],
      ["Evidence", "Nsight Compute counters per step (sm_89), compute-sanitizer (4 tools), every Kaggle run in a ledger."],
    ];
    proto.forEach(([h, b], i) => {
      const x = M + i * 3.0, w = 2.83;
      card(s, x, 4.15, w, 1.95);
      numBadge(s, x + 0.18, 4.3, i + 1, COL.blue);
      txt(s, h, { x: x + 0.62, y: 4.3, w: w - 0.75, h: 0.34, fontSize: 14, bold: true, valign: "middle" });
      txt(s, b, { x: x + 0.18, y: 4.74, w: w - 0.32, h: 1.3, fontSize: 11, color: COL.muted });
    });
    takeaway(s, "13,817 timed rows passed the gate; 2,676 shape × dtype × baseline pairs were compared.");
    s.addNotes("This is our method, and it is what makes the results trustworthy. We start from 146 shapes taken from GPT-2, BERT and a Llama-style model, build a float64 reference, and write a naive kernel in all three data types. Then every optimization is one step. We write down what we expect to happen before writing the code, implement the change as a new algorithm option, and run the correctness gate and compute-sanitizer. A kernel that fails is never timed. Then we confirm the mechanism with Nsight Compute and time it on the T4 against six baselines. We count a win only if the confidence intervals don't overlap, and the headline GEMM wins must also survive clock normalization, because the T4 changes its clock under its 70 watt power cap. Kept variants feed the dispatch table, the C library, the PyTorch extension and finally GPT-2.");
  }

  // =============== 6. Ladders ===============
  {
    const s = content("Methodology: Three Optimization Ladders", "Each rung is one change, measured on the T4 and explained by a hardware counter.", "Method");
    const base = CHART_BASE();
    const mk = (labels, vals, title, x, w, color) => {
      s.addChart(pres.charts.BAR, [{ name: "Cumulative speedup", labels, values: vals }], Object.assign({}, CHART_BASE(), {
        x, y: 1.65, w, h: 2.65, barDir: "col", chartColors: [color], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0\"×\"",
        showTitle: true, title, showLegend: false, valAxisHidden: true, valGridLine: { style: "none" }, barGapWidthPct: 45, catAxisLabelFontSize: 10, objectName: nm("chart"),
      }));
    };
    mk(["Naive", "Tiled", "Reg. 8×8", "128-bit", "Dbl-buf", "WMMA*", "mma.sync*"], [1.0, 1.48, 5.89, 9.54, 11.03, 26.97, 48.82], "GEMM 512×3072×768 (cumulative)", M, 5.55, HEX.navy);
    mk(["Two-pass", "Welford", "Warp/row", "128-bit"], [1.0, 5.82, 10.15, 16.24], "Layer norm 512×768, FP16", 6.45, 3.15, HEX.blue);
    mk(["3-pass", "Online", "Warp/row"], [1.0, 3.14, 8.07], "Softmax 512 cols, FP16", 9.75, 2.83, HEX.green);
    txt(s, "*FP16 Tensor Cores; earlier GEMM rungs FP32. Median, warm L2.", { x: M, y: 4.3, w: 6, h: 0.25, fontSize: 10, color: COL.soft });
    const ev = [
      ["Register blocking", "registers/thread", "37 → 126", "5.0× on large GEMMs"],
      ["Conflict-free 128-bit", "smem bank conflicts", "3.36 M → 0", "1.43× (large)"],
      ["Double buffering", "long-scoreboard stalls", "1.456 → 0.022", "matches cuBLAS FP32 at 44.6% peak"],
      ["Welford, FP32", "FP64 pipe busy", "87% → 0%", "FP64 was costing 4–11×"],
      ["Vectorized layer norm", "instructions", "1.95 M → 1.02 M", "1.60×"],
    ];
    const hx = (t) => ({ text: t, options: { bold: true, color: HEX.white, fill: { color: HEX.navy }, fontSize: 12 } });
    const cx = (t, o = {}) => ({ text: t, options: Object.assign({ fontSize: 12, color: HEX.ink }, o) });
    s.addTable([[hx("Step"), hx("Nsight Compute counter (sm_89)"), hx("Before → after"), hx("T4 effect")],
      ...ev.map(([a, b, c, d]) => [cx(a, { bold: true }), cx(b, { color: HEX.muted }), cx(c, { bold: true, color: HEX.navy }), cx(d, { color: HEX.green })])],
      { x: M, y: 4.6, w: CW, colW: [2.9, 3.3, 2.3, 3.33], border: { type: "solid", color: HEX.line, pt: 0.75 }, fill: { color: HEX.white }, rowH: 0.24, margin: [0.03, 0.08, 0.03, 0.08], fontFace: "Public Sans", objectName: nm("ncu") });
    takeaway(s, "11× in FP32 and 48.8× with Tensor Cores for GEMM, 16.2× for layer norm, 8.1× for softmax.");
    s.addNotes("These are the three ladders. For GEMM on a GPT-2 feed-forward shape, shared-memory tiling, register blocking, 128-bit loads and double buffering take us to 11 times the naive kernel in FP32, and Tensor Cores with mma.sync take the total to almost 49 times. Layer norm goes 16 times faster than the two-pass baseline, and softmax 8 times. The table shows why each step works, measured with hardware counters. Register blocking raises registers per thread from 37 to 126 so each thread computes 64 outputs. The vectorized layout removes all 3.36 million shared-memory bank conflicts. Double buffering cuts memory stalls by a factor of 66. And one surprising finding: the old layer norm spent 87 percent of its time in the slow FP64 unit; switching to an FP32 Welford algorithm removed that entirely.");
  }

  // =============== 7. Results overview ===============
  pres.addSection({ title: "Results" });
  {
    const s = content("Results: ccml Wins 62% of Head-to-Head Comparisons", "Same T4, same shapes and dtypes; a win needs non-overlapping 95% confidence intervals.", "Results");
    card(s, M, 1.7, 3.6, 4.45, { fill: { color: COL.navy }, line: { color: COL.navy } });
    txt(s, "1,572", { x: 1.0, y: 1.85, w: 3.2, h: 0.85, fontSize: 54, bold: true, color: COL.white });
    txt(s, "wins out of 2,521 decided comparisons (62.4%)", { x: 1.0, y: 2.7, w: 3.1, h: 0.55, fontSize: 13, color: COL.white });
    const big = [["96 / 96", "fused masked softmax vs PyTorch eager"], ["113 / 114", "fused residual LN vs PyTorch eager"], ["38 / 38", "FP32 layer norm vs torch.compile"]];
    big.forEach(([n, l], i) => {
      const y = 3.45 + i * 0.86;
      txt(s, n, { x: 1.0, y, w: 3.2, h: 0.45, fontSize: 26, bold: true, color: COL.white });
      txt(s, l, { x: 1.0, y: y + 0.42, w: 3.2, h: 0.32, fontSize: 12, color: COL.tint });
    });
    const base_ = ["Masked softmax vs eager", "Masked softmax vs compile", "Residual LN vs eager", "Residual LN vs compile", "Layer norm vs compile", "Softmax vs compile", "Softmax vs cuDNN", "Matmul vs Triton", "Matmul vs cuBLAS"];
    const W_ = [96, 92, 113, 106, 95, 83, 33, 148, 64], L_ = [0, 4, 1, 7, 17, 12, 26, 75, 141], T_ = [0, 0, 0, 1, 2, 1, 5, 5, 3];
    const labels = base_.map((b, i) => `${b}   ${W_[i]}–${L_[i]}–${T_[i]}`);
    s.addChart(pres.charts.BAR, [
      { name: "Wins", labels, values: W_ }, { name: "Losses", labels, values: L_ }, { name: "Ties", labels, values: T_ },
    ], Object.assign({}, CHART_BASE(), {
      x: 4.6, y: 1.7, w: 7.98, h: 4.45, barDir: "bar", barGrouping: "stacked", chartColors: [HEX.green, HEX.red, HEX.line],
      showValue: false, showLegend: true, legendPos: "t", legendFontSize: 11, legendFontFace: "+mn-lt", legendColor: HEX.muted,
      catAxisOrientation: "maxMin", showTitle: true, title: "Wins–losses–ties per operator and baseline (shape × dtype pairs)", barGapWidthPct: 35, catAxisLabelFontSize: 11, objectName: nm("chart"),
    }));
    takeaway(s, "Fused row-wise kernels dominate; matmul wins on decode and vs Triton, and loses on large shapes to cuBLAS.");
    s.addNotes("Here is the overall scoreboard. Across 2,521 decided comparisons, ccml wins 1,572, which is 62 percent, and every win means the confidence intervals do not overlap. The fused masked softmax wins all 96 shapes against PyTorch, the fused residual layer norm wins 113 of 114, and in FP32 our layer norm beats torch.compile on every one of 38 shapes. We also show where we lose: against cuBLAS on matrix multiplication we win 64 shape-and-dtype pairs and lose 141, and those losses are almost all large GEMMs, where cuBLAS is extremely well tuned. Our next slide shows where the matmul wins come from.");
  }

  // =============== 8. Decode GEMM + roofline ===============
  {
    const s = content("Results: Beating cuBLAS on Decode GEMMs", "With one row per token, split-K fills the SMs that cuBLAS leaves idle.", "Results");
    const hx = (t, al = "left") => ({ text: t, options: { bold: true, color: HEX.white, fill: { color: HEX.navy }, fontSize: 11, align: al } });
    const cx = (t, o = {}) => ({ text: t, options: Object.assign({ fontSize: 11, color: HEX.ink }, o) });
    const rows = [
      ["Llama FFN-down 1×2048×8192", "split-K", "131.8", "231.3", "1.76×"],
      ["GPT-2 S QKV 1×2304×768", "split-K", "11.7", "18.5", "1.58×"],
      ["Llama FFN-up 1×8192×2048", "mma 16×128", "125.2", "178.0", "1.42×"],
      ["GPT-2 M attn-out 1×1024×1024", "split-K", "9.9", "13.9", "1.40×"],
      ["GPT-2 M QKV 1×3072×1024", "mma 16×128", "30.7", "42.6", "1.39×"],
      ["Llama LM-head 1×32000×2048", "split-K", "534.5", "733.2", "1.37×"],
    ];
    s.addTable([[hx("Layer (M×N×K), FP16"), hx("Kernel"), hx("ccml µs", "right"), hx("cuBLAS", "right"), hx("Gain", "right")],
      ...rows.map(([a, b, c, d, e]) => [cx(a), cx(b, { color: HEX.muted }), cx(c, { align: "right" }), cx(d, { align: "right" }), cx(e, { align: "right", bold: true, color: HEX.green })])],
      { x: M, y: 1.7, w: 6.3, colW: [2.6, 1.25, 0.8, 0.95, 0.7], border: { type: "solid", color: HEX.line, pt: 0.75 }, fill: { color: HEX.white }, rowH: 0.36, margin: [0.04, 0.08, 0.04, 0.08], fontFace: "Public Sans", objectName: nm("decode") });
    const st = [["21 / 23", "FP16 decode shapes won"], ["19", "still wins after clock normalization"], ["1.69×", "best clock-normalized gain"]];
    st.forEach(([n, l], i) => {
      const x = M + i * 2.13;
      card(s, x, 4.55, 2.0, 1.25, { fill: { color: COL.card }, line: { color: COL.card } });
      txt(s, n, { x: x + 0.15, y: 4.65, w: 1.75, h: 0.6, fontSize: 28, bold: true, color: COL.green });
      txt(s, l, { x: x + 0.15, y: 5.22, w: 1.75, h: 0.5, fontSize: 11, color: COL.muted });
    });
    s.addImage({ path: PLOTS + "matmul_f16.png", x: 7.3, y: 1.7, w: 5.28, h: 3.3, objectName: nm("roofline"), altText: "FP16 GEMM roofline on the Tesla T4: fastest ccml and fastest baseline per shape against measured and theoretical ceilings" });
    txt(s, "FP16 GEMM roofline on the T4. Decode shapes sit low on the bandwidth slope (left), where exposing parallelism matters more than peak FLOPS.", { x: 7.3, y: 5.05, w: 5.28, h: 0.65, fontSize: 11, color: COL.muted });
    takeaway(s, "Fusing bias + GELU adds 1.23× more at decode; large GEMMs still reach only 0.61× of cuBLAS.");
    s.addNotes("This is our strongest result against the vendor. When the model generates one token, each GEMM has a single row. Our Tensor Core kernel with split-K divides the long K dimension across thread blocks so the whole GPU works. On FP16 decode shapes we beat cuBLAS on 21 of 23. Because the T4 changes its clock with power, we re-checked the wins at equal clock, and 19 remain, up to 1.69 times faster; the largest raw gain is 1.76 times on the Llama feed-forward down-projection. The roofline on the right shows why: decode shapes sit on the memory-bound slope, so parallelism matters more than raw FLOPS. Fusing bias and GELU into the same kernel adds another 1.23 times over cuBLAS plus a separate kernel. To be honest about the limits: on large GEMMs cuBLAS is still faster, and we reach 0.61 of its speed.");
  }

  // =============== 9. Fusion + GPT-2 ===============
  {
    const s = content("Results: Fusion, Bandwidth and a Real Model", "Fused kernels reach the memory roofline, and GPT-2 runs correctly on ccml.", "Results");
    s.addChart(pres.charts.BAR, [{ name: "Median speedup", labels: ["Masked softmax vs eager", "Masked softmax vs ccml unfused", "Masked softmax vs compile", "Residual LN vs eager", "Residual LN vs compile", "Softmax vs compile", "Layer norm vs compile"], values: [3.18, 2.00, 1.97, 1.92, 1.65, 1.94, 1.92] }],
      Object.assign({}, CHART_BASE(), {
        x: M, y: 1.7, w: 5.6, h: 3.25, barDir: "bar", chartColors: [HEX.navy], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00\"×\"",
        showTitle: true, title: "Median speedup over all decided shapes", showLegend: false, valAxisHidden: true, valGridLine: { style: "none" }, catAxisOrientation: "maxMin", barGapWidthPct: 40, objectName: nm("chart"),
      }));
    card(s, M, 5.05, 2.7, 1.1, { fill: { color: COL.card }, line: { color: COL.card } });
    txt(s, "93–111%", { x: M + 0.15, y: 5.12, w: 2.4, h: 0.5, fontSize: 24, bold: true, color: COL.navy });
    txt(s, "of measured DRAM bandwidth (softmax)", { x: M + 0.15, y: 5.6, w: 2.45, h: 0.45, fontSize: 11, color: COL.muted });
    card(s, M + 2.9, 5.05, 2.7, 1.1, { fill: { color: COL.card }, line: { color: COL.card } });
    txt(s, "95–98%", { x: M + 3.05, y: 5.12, w: 2.4, h: 0.5, fontSize: 24, bold: true, color: COL.navy });
    txt(s, "layer norm, all 3 dtypes, 8,192 rows", { x: M + 3.05, y: 5.6, w: 2.45, h: 0.45, fontSize: 11, color: COL.muted });
    // GPT-2
    card(s, 6.6, 1.7, 5.98, 4.45);
    txt(s, "GPT-2 small with ccml kernels", { x: 6.85, y: 1.85, w: 5.5, h: 0.35, fontSize: 16, bold: true });
    txt(s, "patch_model() swaps 25 LayerNorms, 36 Linears, 12 Linear+GELU and all 12 attention softmaxes", { x: 6.85, y: 2.2, w: 5.5, h: 0.45, fontSize: 11, color: COL.muted });
    const ppl = [["37.75889", "stock FP16 perplexity"], ["37.75262", "ccml FP16 perplexity"], ["−0.017%", "change (WikiText-2, 4,096 tokens)"]];
    ppl.forEach(([n, l], i) => {
      const x = 6.85 + i * 1.85;
      txt(s, n, { x, y: 2.7, w: 1.8, h: 0.45, fontSize: 20, bold: true, color: i === 2 ? COL.green : COL.navy });
      txt(s, l, { x, y: 3.13, w: 1.75, h: 0.45, fontSize: 10, color: COL.muted });
    });
    s.addChart(pres.charts.BAR, [
      { name: "Stock (eager attention)", labels: ["1×128", "1×512", "8×128", "8×512"], values: [10.50, 15.05, 26.07, 128.98] },
      { name: "ccml", labels: ["1×128", "1×512", "8×128", "8×512"], values: [9.77, 14.07, 24.96, 114.24] },
    ], Object.assign({}, CHART_BASE(), {
      x: 6.75, y: 3.6, w: 5.7, h: 2.5, barDir: "col", chartColors: [HEX.line, HEX.green], showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 9, dataLabelFormatCode: "0.0",
      showLegend: true, legendPos: "t", legendFontSize: 10, legendFontFace: "+mn-lt", legendColor: HEX.muted, valAxisLogScaleBase: 10, valAxisHidden: true, valGridLine: { style: "none" },
      showTitle: true, title: "Forward latency, ms (batch × seq): ccml 1.04–1.13× faster", titleFontSize: 11, barGapWidthPct: 40, objectName: nm("chart"),
    }));
    takeaway(s, "Correctness held throughout: 11/11 test suites, 4 compute-sanitizer tools clean, 86 extension tests pass.");
    s.addNotes("Fusion is where custom kernels pull furthest ahead. The fused masked softmax is a median 3.2 times faster than PyTorch eager and twice as fast as our own unfused version, and the fused residual layer norm is 1.9 times faster than eager. These kernels run at the memory roofline: 93 to 111 percent of measured DRAM bandwidth for softmax, and 95 to 98 percent for layer norm in all three data types. On the right, a real model. We swapped every layer norm, linear layer and attention softmax in GPT-2 small. Perplexity changes by only 0.017 percent, so the model is unchanged in quality. Against the matching baseline, stock GPT-2 with the same unfused attention, ccml is 4 to 13 percent faster on every shape. Against PyTorch's fused SDPA attention it is still slower, which we attribute to Python dispatch overhead of about 10 to 17 microseconds per call.");
  }

  // =============== 10. Resources + conclusion ===============
  pres.addSection({ title: "Conclusion" });
  {
    const s = content("Resources Used and Conclusion", "Everything ran on free and lab hardware with standard NVIDIA and PyTorch tooling.", "Conclusion");
    const res = [
      [ic.gpu, "Kaggle Tesla T4", "sm_75, 70 W, 40 SMs: every timing, test and sanitizer run"],
      [ic.laptop, "RTX 3050 Laptop", "sm_89: Nsight Compute counters, BF16 Tensor Cores"],
      [ic.code, "CUDA 13.0 toolchain", "nvcc, CMake + Ninja, C ABI library, cpp_extension"],
      [ic.stack, "Baselines", "cuBLAS, cuBLASLt, cuDNN, PyTorch 2.11, torch.compile, Triton 3.6"],
      [ic.search, "Profiling & checking", "Nsight Compute, Nsight Systems, compute-sanitizer"],
      [ic.cpu, "Models & data", "GPT-2 small, WikiText-2; shapes from GPT-2, BERT, Llama-1B"],
    ];
    res.forEach(([im, h, b], i) => {
      const c = i % 2, r = Math.floor(i / 2);
      const x = M + c * 3.6, y = 1.75 + r * 1.42;
      card(s, x, y, 3.45, 1.28, { fill: { color: COL.card }, line: { color: COL.card } });
      s.addShape(pres.shapes.OVAL, { x: x + 0.18, y: y + 0.2, w: 0.56, h: 0.56, fill: { color: COL.white }, line: { color: COL.line }, objectName: nm("icbg") });
      s.addImage({ data: im, x: x + 0.31, y: y + 0.33, w: 0.3, h: 0.3, objectName: nm("ic") });
      txt(s, h, { x: x + 0.88, y: y + 0.17, w: 2.45, h: 0.32, fontSize: 14, bold: true });
      txt(s, b, { x: x + 0.88, y: y + 0.5, w: 2.45, h: 0.72, fontSize: 11, color: COL.muted });
    });
    // conclusion panel
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.05, y: 1.75, w: 4.53, h: 4.12, rectRadius: 0.08, fill: { color: COL.navy }, line: { color: COL.navy }, objectName: nm("concl") });
    txt(s, "Vendor libraries are not the ceiling.", { x: 8.3, y: 1.92, w: 4.1, h: 0.75, fontSize: 20, bold: true, color: COL.white });
    const cl = [
      "Split-K beats cuBLAS on 21 of 23 FP16 decode shapes.",
      "Fusing memory-bound chains wins against every framework baseline.",
      "Every gain is traced to a hardware counter and survives a float64 gate.",
    ];
    cl.forEach((t, i) => {
      const y = 2.8 + i * 0.72;
      s.addShape(pres.shapes.OVAL, { x: 8.3, y: y + 0.02, w: 0.32, h: 0.32, fill: { color: COL.white }, line: { color: COL.white }, objectName: nm("b") });
      txt(s, String(i + 1), { x: 8.3, y: y + 0.02, w: 0.32, h: 0.32, fontSize: 12, bold: true, color: COL.navy, align: "center", valign: "middle" });
      txt(s, t, { x: 8.75, y, w: 3.65, h: 0.62, fontSize: 13, color: COL.white });
    });
    txt(s, "Next: fused flash-style attention, a measured matmul AUTO, C++-side dispatch, sm_80+ pipelines.", { x: 8.3, y: 5.0, w: 4.1, h: 0.7, fontSize: 11, color: COL.tint });
    txt(s, "Repository: ~4,700 lines of CUDA/C++ · 11 test suites · 17 logged optimizations · 13,817 gated timed rows", { x: M, y: 5.95, w: CW, h: 0.3, fontSize: 11, color: COL.soft });
    takeaway(s, "Thank you. Questions?", 6.32);
    s.addNotes("Everything you saw ran on accessible hardware. All timings, tests and sanitizer runs used free Kaggle Tesla T4 sessions; hardware counters came from a laptop RTX 3050, because Kaggle blocks profiler counters. We used the standard CUDA 13 toolchain, compared against cuBLAS, cuDNN, PyTorch, torch.compile and Triton, and checked everything with Nsight Compute and compute-sanitizer. Our conclusion: vendor libraries are not the ceiling. On decode GEMMs split-K beats cuBLAS on 21 of 23 shapes, fused memory-bound kernels beat every framework baseline, and every gain is traced to a hardware counter and survives a float64 correctness check. Next we want a fused attention kernel to close the end-to-end gap with SDPA. Thank you, we're happy to take questions.");
  }

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})().catch((e) => { console.error(e); process.exit(1); });

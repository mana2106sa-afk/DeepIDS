import type {
  ClassificationMetrics,
  ConfusionMatrix,
  CurvePoint,
  EpochMetric,
  FeatureContribution,
  FeatureImportanceItem,
  PredictionResult,
  RawFlowRecord,
  TestSequencePrediction,
  TrainConfig,
  TrainingResult,
} from '../../src/types/deepids.ts';

function sigmoid(x: number): number {
  if (x > 20) return 0.999999998;
  if (x < -20) return 0.000000002;
  return 1 / (1 + Math.exp(-x));
}

function clip(x: number, limit = 5): number {
  if (x > limit) return limit;
  if (x < -limit) return -limit;
  return x;
}

function createRng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

interface LstmCellParams {
  inputDim: number;
  hiddenDim: number;
  W: Float64Array; // [4 * hiddenDim * (inputDim + hiddenDim)]
  b: Float64Array; // [4 * hiddenDim]
  dW: Float64Array;
  db: Float64Array;
  mW: Float64Array;
  vW: Float64Array;
  mb: Float64Array;
  vb: Float64Array;
}

function createLstmCell(inputDim: number, hiddenDim: number, rng: () => number): LstmCellParams {
  const concatDim = inputDim + hiddenDim;
  const weightCount = 4 * hiddenDim * concatDim;
  const scale = Math.sqrt(2 / (inputDim + hiddenDim));
  const W = new Float64Array(weightCount);
  for (let i = 0; i < weightCount; i++) {
    W[i] = (rng() * 2 - 1) * scale;
  }
  const b = new Float64Array(4 * hiddenDim);
  // Forget gate bias initialized to 1.0 for stable gradient flow
  for (let h = hiddenDim; h < 2 * hiddenDim; h++) {
    b[h] = 1.0;
  }
  return {
    inputDim,
    hiddenDim,
    W,
    b,
    dW: new Float64Array(weightCount),
    db: new Float64Array(4 * hiddenDim),
    mW: new Float64Array(weightCount),
    vW: new Float64Array(weightCount),
    mb: new Float64Array(4 * hiddenDim),
    vb: new Float64Array(4 * hiddenDim),
  };
}

interface LstmStepCache {
  x: Float64Array;
  hPrev: Float64Array;
  cPrev: Float64Array;
  i: Float64Array;
  f: Float64Array;
  g: Float64Array;
  o: Float64Array;
  c: Float64Array;
  tanhC: Float64Array;
  h: Float64Array;
}

function forwardLstmSequence(
  cell: LstmCellParams,
  seq: number[][],
  reverse: boolean
): LstmStepCache[] {
  const T = seq.length;
  const H = cell.hiddenDim;
  const D = cell.inputDim;
  const concatDim = D + H;
  const caches: LstmStepCache[] = new Array(T);

  let hPrev = new Float64Array(H);
  let cPrev = new Float64Array(H);

  for (let step = 0; step < T; step++) {
    const t = reverse ? T - 1 - step : step;
    const xArr = seq[t];
    const x = new Float64Array(D);
    for (let j = 0; j < D; j++) x[j] = xArr[j];

    const iGate = new Float64Array(H);
    const fGate = new Float64Array(H);
    const gGate = new Float64Array(H);
    const oGate = new Float64Array(H);
    const c = new Float64Array(H);
    const tanhC = new Float64Array(H);
    const h = new Float64Array(H);

    // Compute 4 gates: [i, f, g, o]
    for (let gate = 0; gate < 4; gate++) {
      for (let u = 0; u < H; u++) {
        const rowIdx = gate * H + u;
        let sum = cell.b[rowIdx];
        const wOffset = rowIdx * concatDim;
        for (let j = 0; j < D; j++) {
          sum += cell.W[wOffset + j] * x[j];
        }
        for (let j = 0; j < H; j++) {
          sum += cell.W[wOffset + D + j] * hPrev[j];
        }
        if (gate === 0) iGate[u] = sigmoid(sum);
        else if (gate === 1) fGate[u] = sigmoid(sum);
        else if (gate === 2) gGate[u] = Math.tanh(sum);
        else oGate[u] = sigmoid(sum);
      }
    }

    for (let u = 0; u < H; u++) {
      const cVal = fGate[u] * cPrev[u] + iGate[u] * gGate[u];
      c[u] = cVal;
      const tc = Math.tanh(cVal);
      tanhC[u] = tc;
      h[u] = oGate[u] * tc;
    }

    caches[t] = {
      x,
      hPrev,
      cPrev,
      i: iGate,
      f: fGate,
      g: gGate,
      o: oGate,
      c,
      tanhC,
      h,
    };
    hPrev = h;
    cPrev = c;
  }

  return caches;
}

function backwardLstmSequence(
  cell: LstmCellParams,
  caches: LstmStepCache[],
  dhTotal: Float64Array[],
  reverse: boolean
): void {
  const T = caches.length;
  const H = cell.hiddenDim;
  const D = cell.inputDim;
  const concatDim = D + H;

  const dhNext = new Float64Array(H);
  const dcNext = new Float64Array(H);

  for (let step = T - 1; step >= 0; step--) {
    const t = reverse ? T - 1 - step : step;
    const cache = caches[t];

    const dh = new Float64Array(H);
    for (let u = 0; u < H; u++) {
      dh[u] = dhTotal[t][u] + dhNext[u];
    }

    const dc = new Float64Array(H);
    const dGates = new Float64Array(4 * H);

    for (let u = 0; u < H; u++) {
      const tc = cache.tanhC[u];
      const oVal = cache.o[u];
      const doRaw = dh[u] * tc * oVal * (1 - oVal);
      dc[u] = dh[u] * oVal * (1 - tc * tc) + dcNext[u];

      const diRaw = dc[u] * cache.g[u] * cache.i[u] * (1 - cache.i[u]);
      const dfRaw = dc[u] * cache.cPrev[u] * cache.f[u] * (1 - cache.f[u]);
      const dgRaw = dc[u] * cache.i[u] * (1 - cache.g[u] * cache.g[u]);

      dGates[u] = diRaw;
      dGates[H + u] = dfRaw;
      dGates[2 * H + u] = dgRaw;
      dGates[3 * H + u] = doRaw;

      dcNext[u] = dc[u] * cache.f[u];
    }

    dhNext.fill(0);
    for (let rowIdx = 0; rowIdx < 4 * H; rowIdx++) {
      const dg = dGates[rowIdx];
      cell.db[rowIdx] += dg;
      const wOffset = rowIdx * concatDim;
      for (let j = 0; j < D; j++) {
        cell.dW[wOffset + j] += dg * cache.x[j];
      }
      for (let j = 0; j < H; j++) {
        cell.dW[wOffset + D + j] += dg * cache.hPrev[j];
        dhNext[j] += dg * cell.W[wOffset + D + j];
      }
    }
  }
}

function adamStep(
  param: Float64Array,
  grad: Float64Array,
  m: Float64Array,
  v: Float64Array,
  lr: number,
  tStep: number,
  batchScale: number
): number {
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const b1Corr = 1 - Math.pow(beta1, tStep);
  const b2Corr = 1 - Math.pow(beta2, tStep);
  let gradSqSum = 0;

  for (let i = 0; i < param.length; i++) {
    const g = clip(grad[i] * batchScale, 5);
    gradSqSum += g * g;
    m[i] = beta1 * m[i] + (1 - beta1) * g;
    v[i] = beta2 * v[i] + (1 - beta2) * g * g;
    const mHat = m[i] / b1Corr;
    const vHat = v[i] / b2Corr;
    param[i] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
    grad[i] = 0;
  }
  return gradSqSum;
}

export interface TrainedBiLstmModel {
  inputDim: number;
  hiddenDim: number;
  attnDim: number;
  windowSize: number;
  featureNames: string[];
  fwd: LstmCellParams;
  bwd: LstmCellParams;
  Wa: Float64Array; // [attnDim * 2H]
  ba: Float64Array; // [attnDim]
  va: Float64Array; // [attnDim]
  wo: Float64Array; // [2H]
  bo: number;
  focalGamma: number;
  focalAlpha: number;
  decisionThreshold: number;
}

function forwardBiLstmAttention(
  model: TrainedBiLstmModel,
  seq: number[][]
): {
  prob: number;
  logit: number;
  attnWeights: number[];
  fwdCaches: LstmStepCache[];
  bwdCaches: LstmStepCache[];
  biHidden: Float64Array[];
  uAttn: Float64Array[];
  context: Float64Array;
} {
  const T = seq.length;
  const H = model.hiddenDim;
  const twoH = 2 * H;
  const A = model.attnDim;

  const fwdCaches = forwardLstmSequence(model.fwd, seq, false);
  const bwdCaches = forwardLstmSequence(model.bwd, seq, true);

  const biHidden: Float64Array[] = new Array(T);
  const uAttn: Float64Array[] = new Array(T);
  const scores = new Float64Array(T);
  let maxScore = -Infinity;

  for (let t = 0; t < T; t++) {
    const ht = new Float64Array(twoH);
    for (let u = 0; u < H; u++) {
      ht[u] = fwdCaches[t].h[u];
      ht[H + u] = bwdCaches[t].h[u];
    }
    biHidden[t] = ht;

    const ut = new Float64Array(A);
    let et = 0;
    for (let a = 0; a < A; a++) {
      let s = model.ba[a];
      const offset = a * twoH;
      for (let j = 0; j < twoH; j++) {
        s += model.Wa[offset + j] * ht[j];
      }
      const tanhVal = Math.tanh(s);
      ut[a] = tanhVal;
      et += model.va[a] * tanhVal;
    }
    uAttn[t] = ut;
    scores[t] = et;
    if (et > maxScore) maxScore = et;
  }

  let expSum = 0;
  const attnWeights = new Array<number>(T);
  for (let t = 0; t < T; t++) {
    const e = Math.exp(scores[t] - maxScore);
    attnWeights[t] = e;
    expSum += e;
  }
  const context = new Float64Array(twoH);
  for (let t = 0; t < T; t++) {
    attnWeights[t] /= expSum || 1;
    const w = attnWeights[t];
    const ht = biHidden[t];
    for (let j = 0; j < twoH; j++) {
      context[j] += w * ht[j];
    }
  }

  let logit = model.bo;
  for (let j = 0; j < twoH; j++) {
    logit += model.wo[j] * context[j];
  }
  const prob = sigmoid(logit);

  return {
    prob,
    logit,
    attnWeights,
    fwdCaches,
    bwdCaches,
    biHidden,
    uAttn,
    context,
  };
}

function focalLossValue(prob: number, y: number, gamma: number, alpha: number): number {
  const p = Math.min(1 - 1e-7, Math.max(1e-7, prob));
  const pt = y === 1 ? p : 1 - p;
  const alphaT = y === 1 ? alpha : 1 - alpha;
  return -alphaT * Math.pow(1 - pt, gamma) * Math.log(pt);
}

function focalLossGradLogit(prob: number, y: number, gamma: number, alpha: number): number {
  const p = Math.min(1 - 1e-7, Math.max(1e-7, prob));
  if (y === 1) {
    return alpha * Math.pow(1 - p, gamma) * (gamma * p * Math.log(p) - (1 - p));
  }
  return (1 - alpha) * Math.pow(p, gamma) * (-gamma * (1 - p) * Math.log(1 - p) + p);
}

function buildTrainingSequences(
  X: number[][],
  y: number[],
  windowSize: number
): { seqs: number[][][]; labels: number[] } {
  const normalPool: number[][] = [];
  const attackPool: number[][] = [];
  for (let i = 0; i < X.length; i++) {
    if (y[i] === 0) normalPool.push(X[i]);
    else attackPool.push(X[i]);
  }

  const seqs: number[][][] = [];
  const labels: number[] = [];

  // Build coherent normal sequences
  for (let i = 0; i + windowSize <= normalPool.length; i += Math.max(1, Math.floor(windowSize / 2))) {
    seqs.push(normalPool.slice(i, i + windowSize));
    labels.push(0);
  }

  // Build coherent attack sequences + mixed boundary sequences where final timesteps are attacks
  for (let i = 0; i + windowSize <= attackPool.length; i += Math.max(1, Math.floor(windowSize / 2))) {
    seqs.push(attackPool.slice(i, i + windowSize));
    labels.push(1);
  }

  // Also add transition sequences (normal prefix + attack tail) so attention learns burst onset
  const transitionCount = Math.min(
    Math.floor(attackPool.length / 2),
    Math.floor(normalPool.length / 2),
    120
  );
  const splitPt = Math.max(1, Math.floor(windowSize / 2));
  for (let k = 0; k < transitionCount; k++) {
    const seq: number[][] = [];
    for (let t = 0; t < windowSize; t++) {
      if (t < splitPt) {
        seq.push(normalPool[(k * 3 + t) % normalPool.length]);
      } else {
        seq.push(attackPool[(k * 2 + t) % attackPool.length]);
      }
    }
    seqs.push(seq);
    labels.push(1);
  }

  return { seqs, labels };
}

function buildTestSequences(
  X: number[][],
  y: number[],
  subtypes: string[],
  windowSize: number
): { seqs: number[][][]; labels: number[]; subtypes: string[]; endIndices: number[] } {
  const seqs: number[][][] = [];
  const labels: number[] = [];
  const outSubtypes: string[] = [];
  const endIndices: number[] = [];

  for (let i = windowSize - 1; i < X.length; i++) {
    const window: number[][] = [];
    for (let t = i - windowSize + 1; t <= i; t++) {
      window.push(X[t]);
    }
    seqs.push(window);
    labels.push(y[i]);
    outSubtypes.push(subtypes[i]);
    endIndices.push(i);
  }

  return { seqs, labels, subtypes: outSubtypes, endIndices };
}

function computeConfusionAndMetrics(
  probs: number[],
  labels: number[],
  threshold = 0.5
): { cm: ConfusionMatrix; metrics: ClassificationMetrics } {
  let tn = 0;
  let fp = 0;
  let fn = 0;
  let tp = 0;

  for (let i = 0; i < labels.length; i++) {
    const pred = probs[i] >= threshold ? 1 : 0;
    const actual = labels[i];
    if (actual === 0 && pred === 0) tn++;
    else if (actual === 0 && pred === 1) fp++;
    else if (actual === 1 && pred === 0) fn++;
    else tp++;
  }

  const total = Math.max(1, tn + fp + fn + tp);
  const accuracy = (tp + tn) / total;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1Score = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const falsePositiveRate = fp + tn > 0 ? fp / (fp + tn) : 0;
  const specificity = tn + fp > 0 ? tn / (tn + fp) : 0;

  const rocPts = buildRocCurve(probs, labels);
  const prPts = buildPrCurve(probs, labels);
  const rocAuc = trapezoidalAuc(rocPts);
  const prAuc = trapezoidalAuc(prPts);

  return {
    cm: { tn, fp, fn, tp },
    metrics: {
      accuracy: Number((accuracy * 100).toFixed(2)),
      precision: Number((precision * 100).toFixed(2)),
      recall: Number((recall * 100).toFixed(2)),
      f1Score: Number((f1Score * 100).toFixed(2)),
      falsePositiveRate: Number((falsePositiveRate * 100).toFixed(2)),
      specificity: Number((specificity * 100).toFixed(2)),
      rocAuc: Number(rocAuc.toFixed(4)),
      prAuc: Number(prAuc.toFixed(4)),
    },
  };
}

function buildRocCurve(probs: number[], labels: number[]): CurvePoint[] {
  const totalPos = Math.max(1, labels.filter((l) => l === 1).length);
  const totalNeg = Math.max(1, labels.filter((l) => l === 0).length);
  const thresholds = Array.from({ length: 21 }, (_, idx) => 1 - idx / 20);

  return thresholds.map((th) => {
    let tp = 0;
    let fp = 0;
    for (let i = 0; i < labels.length; i++) {
      if (probs[i] >= th) {
        if (labels[i] === 1) tp++;
        else fp++;
      }
    }
    return {
      x: Number((fp / totalNeg).toFixed(4)),
      y: Number((tp / totalPos).toFixed(4)),
      threshold: Number(th.toFixed(2)),
    };
  });
}

function buildPrCurve(probs: number[], labels: number[]): CurvePoint[] {
  const totalPos = Math.max(1, labels.filter((l) => l === 1).length);
  const thresholds = Array.from({ length: 21 }, (_, idx) => 1 - idx / 20);
  const points: CurvePoint[] = [{ x: 0, y: 1, threshold: 1 }];

  for (const th of thresholds) {
    let tp = 0;
    let fp = 0;
    for (let i = 0; i < labels.length; i++) {
      if (probs[i] >= th) {
        if (labels[i] === 1) tp++;
        else fp++;
      }
    }
    if (tp + fp === 0) continue;
    points.push({
      x: Number((tp / totalPos).toFixed(4)),
      y: Number((tp / (tp + fp)).toFixed(4)),
      threshold: Number(th.toFixed(2)),
    });
  }
  points.sort((a, b) => a.x - b.x);
  return points;
}

function trapezoidalAuc(pts: CurvePoint[]): number {
  let auc = 0;
  for (let i = 1; i < pts.length; i++) {
    const dx = pts[i].x - pts[i - 1].x;
    const avgY = (pts[i].y + pts[i - 1].y) / 2;
    auc += dx * avgY;
  }
  return Math.max(0, Math.min(1, auc));
}

function trainBaselineCrossEntropy(
  origTrainX: number[][],
  origTrainY: number[],
  testSeqs: number[][][],
  testLabels: number[],
  inputDim: number
): { cm: ConfusionMatrix; metrics: ClassificationMetrics } {
  // Standard unweighted logistic baseline trained on imbalanced data (no SMOTE-ENN, no Focal Loss, no BiLSTM-Attn)
  const w = new Float64Array(inputDim);
  let b = 0;
  const lr = 0.08;
  for (let epoch = 0; epoch < 14; epoch++) {
    for (let i = 0; i < origTrainX.length; i++) {
      let z = b;
      const row = origTrainX[i];
      for (let j = 0; j < inputDim; j++) z += w[j] * row[j];
      const p = sigmoid(z);
      const err = p - origTrainY[i];
      b -= lr * err;
      for (let j = 0; j < inputDim; j++) {
        w[j] -= lr * err * row[j];
      }
    }
  }

  const probs = testSeqs.map((seq) => {
    const last = seq[seq.length - 1];
    let z = b;
    for (let j = 0; j < inputDim; j++) z += w[j] * last[j];
    return sigmoid(z);
  });

  return computeConfusionAndMetrics(probs, testLabels, 0.5);
}

export interface TrainingBundle {
  model: TrainedBiLstmModel;
  result: TrainingResult;
}

export function trainBiLstmAttention(
  trainX: number[][],
  trainY: number[],
  testX: number[][],
  testY: number[],
  testSubtypes: string[],
  rawTestRows: RawFlowRecord[],
  testRawIndices: number[],
  featureNames: string[],
  config: TrainConfig
): TrainingBundle {
  const startTime = Date.now();
  const rng = createRng(7741);

  const windowSize = Math.max(3, Math.min(12, config.windowSize));
  const hiddenDim = Math.max(6, Math.min(24, config.hiddenUnits));
  const attnDim = hiddenDim;
  const twoH = 2 * hiddenDim;
  const inputDim = trainX[0].length;

  const trainData = buildTrainingSequences(trainX, trainY, windowSize);
  const testData = buildTestSequences(testX, testY, testSubtypes, windowSize);

  if (trainData.seqs.length < 10 || testData.seqs.length < 5) {
    throw new Error('Not enough sequence samples to train and evaluate BiLSTM. Reduce window size.');
  }

  // Stratified split of training sequences into fit vs validation subsets
  const valRatio = Math.max(0.1, Math.min(0.35, config.validationSplit ?? 0.2));
  const normalSeqIdx: number[] = [];
  const attackSeqIdx: number[] = [];
  for (let i = 0; i < trainData.labels.length; i++) {
    if (trainData.labels[i] === 0) normalSeqIdx.push(i);
    else attackSeqIdx.push(i);
  }
  const valNormalCount = Math.max(1, Math.round(normalSeqIdx.length * valRatio));
  const valAttackCount = Math.max(1, Math.round(attackSeqIdx.length * valRatio));
  const valIndexSet = new Set<number>([
    ...normalSeqIdx.slice(-valNormalCount),
    ...attackSeqIdx.slice(-valAttackCount),
  ]);

  const fitSeqs: number[][][] = [];
  const fitLabels: number[] = [];
  const valSeqs: number[][][] = [];
  const valLabels: number[] = [];

  for (let i = 0; i < trainData.seqs.length; i++) {
    if (valIndexSet.has(i)) {
      valSeqs.push(trainData.seqs[i]);
      valLabels.push(trainData.labels[i]);
    } else {
      fitSeqs.push(trainData.seqs[i]);
      fitLabels.push(trainData.labels[i]);
    }
  }

  const fwd = createLstmCell(inputDim, hiddenDim, rng);
  const bwd = createLstmCell(inputDim, hiddenDim, rng);

  const scaleA = Math.sqrt(2 / (twoH + attnDim));
  const Wa = new Float64Array(attnDim * twoH);
  for (let i = 0; i < Wa.length; i++) Wa[i] = (rng() * 2 - 1) * scaleA;
  const ba = new Float64Array(attnDim);
  const va = new Float64Array(attnDim);
  for (let i = 0; i < attnDim; i++) va[i] = (rng() * 2 - 1) * 0.25;

  const wo = new Float64Array(twoH);
  for (let i = 0; i < twoH; i++) wo[i] = (rng() * 2 - 1) * Math.sqrt(1 / twoH);

  const model: TrainedBiLstmModel = {
    inputDim,
    hiddenDim,
    attnDim,
    windowSize,
    featureNames,
    fwd,
    bwd,
    Wa,
    ba,
    va,
    wo,
    bo: 0,
    focalGamma: config.focalGamma,
    focalAlpha: config.focalAlpha,
    decisionThreshold: 0.5,
  };

  // Gradient + Adam buffers for attention and output head
  const dWa = new Float64Array(Wa.length);
  const mWa = new Float64Array(Wa.length);
  const vWa = new Float64Array(Wa.length);

  const dba = new Float64Array(attnDim);
  const mba = new Float64Array(attnDim);
  const vba = new Float64Array(attnDim);

  const dva = new Float64Array(attnDim);
  const mva = new Float64Array(attnDim);
  const vva = new Float64Array(attnDim);

  const dwo = new Float64Array(twoH);
  const mwo = new Float64Array(twoH);
  const vwo = new Float64Array(twoH);

  let dbo = 0;
  let mbo = 0;
  let vbo = 0;

  const indices = Array.from({ length: fitSeqs.length }, (_, i) => i);
  const epochHistory: EpochMetric[] = [];
  let adamStepCount = 0;
  const epochs = Math.max(5, Math.min(40, config.epochs));
  const batchSize = Math.max(8, Math.min(64, config.batchSize));

  for (let epoch = 1; epoch <= epochs; epoch++) {
    // Shuffle training sequence indices
    for (let i = indices.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = indices[i];
      indices[i] = indices[j];
      indices[j] = tmp;
    }

    let epochTrainLoss = 0;
    let epochTrainCorrect = 0;
    let epochGradNormSum = 0;
    let batchCount = 0;

    for (let start = 0; start < indices.length; start += batchSize) {
      const end = Math.min(indices.length, start + batchSize);
      const actualBatch = end - start;

      for (let bIdx = start; bIdx < end; bIdx++) {
        const sIdx = indices[bIdx];
        const seq = fitSeqs[sIdx];
        const y = fitLabels[sIdx];

        const fwdRes = forwardBiLstmAttention(model, seq);
        const loss = focalLossValue(fwdRes.prob, y, config.focalGamma, config.focalAlpha);
        epochTrainLoss += loss;
        if ((fwdRes.prob >= 0.5 ? 1 : 0) === y) epochTrainCorrect++;

        const dLogit = focalLossGradLogit(fwdRes.prob, y, config.focalGamma, config.focalAlpha);

        // Output layer grads
        dbo += dLogit;
        const dContext = new Float64Array(twoH);
        for (let j = 0; j < twoH; j++) {
          dwo[j] += dLogit * fwdRes.context[j];
          dContext[j] = dLogit * model.wo[j];
        }

        // Attention softmax + additive score grads
        const T = seq.length;
        const dAlpha = new Float64Array(T);
        let dotAlphaDAlpha = 0;
        for (let t = 0; t < T; t++) {
          let da = 0;
          const ht = fwdRes.biHidden[t];
          for (let j = 0; j < twoH; j++) {
            da += dContext[j] * ht[j];
          }
          dAlpha[t] = da;
          dotAlphaDAlpha += fwdRes.attnWeights[t] * da;
        }

        const dhFwdAll: Float64Array[] = Array.from({ length: T }, () => new Float64Array(hiddenDim));
        const dhBwdAll: Float64Array[] = Array.from({ length: T }, () => new Float64Array(hiddenDim));

        for (let t = 0; t < T; t++) {
          const alphaT = fwdRes.attnWeights[t];
          const dScore = alphaT * (dAlpha[t] - dotAlphaDAlpha);
          const ht = fwdRes.biHidden[t];
          const ut = fwdRes.uAttn[t];

          for (let a = 0; a < attnDim; a++) {
            dva[a] += dScore * ut[a];
            const du = dScore * model.va[a] * (1 - ut[a] * ut[a]);
            dba[a] += du;
            const offset = a * twoH;
            for (let j = 0; j < twoH; j++) {
              dWa[offset + j] += du * ht[j];
              const dhPart = du * model.Wa[offset + j];
              if (j < hiddenDim) dhFwdAll[t][j] += dhPart;
              else dhBwdAll[t][j - hiddenDim] += dhPart;
            }
          }

          // Direct path from context = sum(alpha_t * h_t)
          for (let j = 0; j < hiddenDim; j++) {
            dhFwdAll[t][j] += alphaT * dContext[j];
            dhBwdAll[t][j] += alphaT * dContext[hiddenDim + j];
          }
        }

        backwardLstmSequence(model.fwd, fwdRes.fwdCaches, dhFwdAll, false);
        backwardLstmSequence(model.bwd, fwdRes.bwdCaches, dhBwdAll, true);
      }

      // Adam update
      adamStepCount++;
      const invB = 1 / actualBatch;
      let sqNorm = 0;
      sqNorm += adamStep(model.fwd.W, model.fwd.dW, model.fwd.mW, model.fwd.vW, config.learningRate, adamStepCount, invB);
      sqNorm += adamStep(model.fwd.b, model.fwd.db, model.fwd.mb, model.fwd.vb, config.learningRate, adamStepCount, invB);
      sqNorm += adamStep(model.bwd.W, model.bwd.dW, model.bwd.mW, model.bwd.vW, config.learningRate, adamStepCount, invB);
      sqNorm += adamStep(model.bwd.b, model.bwd.db, model.bwd.mb, model.bwd.vb, config.learningRate, adamStepCount, invB);
      sqNorm += adamStep(model.Wa, dWa, mWa, vWa, config.learningRate, adamStepCount, invB);
      sqNorm += adamStep(model.ba, dba, mba, vba, config.learningRate, adamStepCount, invB);
      sqNorm += adamStep(model.va, dva, mva, vva, config.learningRate, adamStepCount, invB);
      sqNorm += adamStep(model.wo, dwo, mwo, vwo, config.learningRate, adamStepCount, invB);

      // Bias scalar bo Adam step
      const gBo = clip(dbo * invB, 5);
      dbo = 0;
      mbo = 0.9 * mbo + 0.1 * gBo;
      vbo = 0.999 * vbo + 0.001 * gBo * gBo;
      const mBoHat = mbo / (1 - Math.pow(0.9, adamStepCount));
      const vBoHat = vbo / (1 - Math.pow(0.999, adamStepCount));
      model.bo -= (config.learningRate * mBoHat) / (Math.sqrt(vBoHat) + 1e-8);

      epochGradNormSum += Math.sqrt(sqNorm);
      batchCount++;
    }

    // Evaluate validation split
    let valLoss = 0;
    const valProbs: number[] = [];
    for (let i = 0; i < valSeqs.length; i++) {
      const res = forwardBiLstmAttention(model, valSeqs[i]);
      valProbs.push(res.prob);
      valLoss += focalLossValue(res.prob, valLabels[i], config.focalGamma, config.focalAlpha);
    }

    const valEval = computeConfusionAndMetrics(valProbs, valLabels, 0.5);
    epochHistory.push({
      epoch,
      trainLoss: Number((epochTrainLoss / Math.max(1, fitSeqs.length)).toFixed(4)),
      valLoss: Number((valLoss / Math.max(1, valSeqs.length)).toFixed(4)),
      trainAccuracy: Number(((epochTrainCorrect / Math.max(1, fitSeqs.length)) * 100).toFixed(2)),
      valAccuracy: valEval.metrics.accuracy,
      valF1: valEval.metrics.f1Score,
      valAttackRecall: valEval.metrics.recall,
      gradNorm: Number((epochGradNormSum / Math.max(1, batchCount)).toFixed(3)),
    });
  }

  // Calibrate optimal F1 decision threshold on validation probabilities (between 0.35 and 0.65)
  const valFinalProbs = valSeqs.map((seq) => forwardBiLstmAttention(model, seq).prob);
  let bestThreshold = 0.5;
  let bestScore = -1;
  for (let th = 0.35; th <= 0.651; th += 0.05) {
    const evalTh = computeConfusionAndMetrics(valFinalProbs, valLabels, th);
    const score = evalTh.metrics.f1Score - evalTh.metrics.falsePositiveRate * 0.35;
    if (score > bestScore) {
      bestScore = score;
      bestThreshold = Number(th.toFixed(2));
    }
  }
  model.decisionThreshold = bestThreshold;

  // Evaluate final model on strictly held-out test sequences
  const finalProbs: number[] = [];
  const allAttentions: number[][] = [];
  for (let i = 0; i < testData.seqs.length; i++) {
    const res = forwardBiLstmAttention(model, testData.seqs[i]);
    finalProbs.push(res.prob);
    allAttentions.push(res.attnWeights);
  }

  const finalEval = computeConfusionAndMetrics(finalProbs, testData.labels, bestThreshold);
  const rocCurve = buildRocCurve(finalProbs, testData.labels);
  const prCurve = buildPrCurve(finalProbs, testData.labels);

  // Train baseline unweighted model on imbalanced raw train split for empirical comparison
  const baseline = trainBaselineCrossEntropy(
    trainX,
    trainY,
    testData.seqs,
    testData.labels,
    inputDim
  );

  // Mean attention weights for Normal vs Attack sequences
  const normalAttn = new Array<number>(windowSize).fill(0);
  const attackAttn = new Array<number>(windowSize).fill(0);
  let normCount = 0;
  let atkCount = 0;
  for (let i = 0; i < testData.labels.length; i++) {
    const w = allAttentions[i];
    if (testData.labels[i] === 0) {
      normCount++;
      for (let t = 0; t < windowSize; t++) normalAttn[t] += w[t];
    } else {
      atkCount++;
      for (let t = 0; t < windowSize; t++) attackAttn[t] += w[t];
    }
  }
  for (let t = 0; t < windowSize; t++) {
    normalAttn[t] = Number((normalAttn[t] / Math.max(1, normCount)).toFixed(4));
    attackAttn[t] = Number((attackAttn[t] / Math.max(1, atkCount)).toFixed(4));
  }

  // Feature importance via input-gate L2 weight magnitude across forward + backward LSTMs
  const concatDim = inputDim + hiddenDim;
  const rawImportances = new Array<number>(inputDim).fill(0);
  for (let j = 0; j < inputDim; j++) {
    let mag = 0;
    for (let row = 0; row < 4 * hiddenDim; row++) {
      const wf = model.fwd.W[row * concatDim + j];
      const wb = model.bwd.W[row * concatDim + j];
      mag += Math.abs(wf) + Math.abs(wb);
    }
    rawImportances[j] = mag;
  }
  const maxImp = Math.max(1e-6, ...rawImportances);
  const featureImportance: FeatureImportanceItem[] = featureNames
    .map((name, idx) => ({
      feature: name,
      importance: Number(((rawImportances[idx] / maxImp) * 100).toFixed(1)),
    }))
    .sort((a, b) => b.importance - a.importance)
    .slice(0, 10);

  // Collect sample test predictions for inspection table
  const testPredictions: TestSequencePrediction[] = [];
  const atkIndices = testData.labels
    .map((lbl, idx) => ({ lbl, idx }))
    .filter((x) => x.lbl === 1)
    .slice(0, 14)
    .map((x) => x.idx);
  const normIndices = testData.labels
    .map((lbl, idx) => ({ lbl, idx }))
    .filter((x) => x.lbl === 0)
    .slice(0, 14)
    .map((x) => x.idx);
  const combinedInspect = [...atkIndices, ...normIndices].sort((a, b) => a - b);

  for (const idx of combinedInspect) {
    const prob = finalProbs[idx];
    const predLabel = prob >= bestThreshold ? 'ATTACK' : 'NORMAL';
    const actualLabel = testData.labels[idx] === 1 ? 'ATTACK' : 'NORMAL';
    const rawIdx = testRawIndices[testData.endIndices[idx]];
    const rawRow = rawTestRows[rawIdx] ?? {};
    const snap: Record<string, number | string> = {};
    const keys = Object.keys(rawRow).slice(0, 6);
    for (const k of keys) {
      snap[k] = rawRow[k] ?? '—';
    }

    testPredictions.push({
      index: idx,
      actualLabel,
      predictedLabel: predLabel,
      attackProbability: Number(prob.toFixed(4)),
      subtype: testData.subtypes[idx],
      correct: predLabel === actualLabel,
      attentionWeights: allAttentions[idx].map((w) => Number(w.toFixed(3))),
      rawSnapshot: snap,
    });
  }

  const parameterCount =
    model.fwd.W.length +
    model.fwd.b.length +
    model.bwd.W.length +
    model.bwd.b.length +
    model.Wa.length +
    model.ba.length +
    model.va.length +
    model.wo.length +
    1;

  return {
    model,
    result: {
      modelId: `deepids-bilstm-attn-${Date.now()}`,
      architecture: `BiLSTM(${hiddenDim}x2) + BahdanauAttention(${attnDim}) + FocalLoss(γ=${config.focalGamma}, α=${config.focalAlpha})`,
      sequenceTrainShape: [fitSeqs.length, windowSize, inputDim],
      sequenceValShape: [valSeqs.length, windowSize, inputDim],
      sequenceTestShape: [testData.seqs.length, windowSize, inputDim],
      parameterCount,
      trainingDurationMs: Date.now() - startTime,
      config,
      epochHistory,
      confusionMatrix: finalEval.cm,
      metrics: finalEval.metrics,
      baselineMetrics: baseline.metrics,
      baselineConfusionMatrix: baseline.cm,
      rocCurve,
      prCurve,
      meanAttentionByTimestep: {
        normal: normalAttn,
        attack: attackAttn,
      },
      featureImportance,
      testPredictions,
    },
  };
}

export function predictFlowSequence(
  model: TrainedBiLstmModel,
  normalizedVector: number[],
  contextHistory?: number[][]
): PredictionResult {
  const tStart = performance.now();
  const T = model.windowSize;
  const seq: number[][] = [];

  if (contextHistory && contextHistory.length > 0) {
    const neededPrefix = T - 1;
    const prefix = contextHistory.slice(-neededPrefix);
    while (seq.length + prefix.length < neededPrefix) {
      seq.push(normalizedVector);
    }
    for (const p of prefix) seq.push(p);
    seq.push(normalizedVector);
  } else {
    for (let t = 0; t < T; t++) seq.push(normalizedVector);
  }

  const fwd = forwardBiLstmAttention(model, seq);
  const prob = fwd.prob;
  const label: 'NORMAL' | 'ATTACK' = prob >= model.decisionThreshold ? 'ATTACK' : 'NORMAL';
  const confidence = label === 'ATTACK' ? prob : 1 - prob;
  const focalMargin = Math.abs(prob - model.decisionThreshold);

  // Per-feature sensitivity (perturbation attribution)
  const contributions: FeatureContribution[] = [];
  for (let j = 0; j < model.inputDim; j++) {
    const perturbedSeq = seq.map((row, idx) => {
      if (idx < seq.length - 1) return row;
      const copy = [...row];
      copy[j] = 0; // Neutral baseline
      return copy;
    });
    const baseProb = forwardBiLstmAttention(model, perturbedSeq).prob;
    contributions.push({
      feature: model.featureNames[j] ?? `Feature ${j + 1}`,
      value: Number(normalizedVector[j].toFixed(3)),
      zScore: Number(normalizedVector[j].toFixed(3)),
      contribution: Number(((prob - baseProb) * 100).toFixed(2)),
    });
  }

  contributions.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));

  return {
    label,
    attackProbability: Number(prob.toFixed(4)),
    normalProbability: Number((1 - prob).toFixed(4)),
    confidence: Number((confidence * 100).toFixed(2)),
    focalLossMargin: Number(focalMargin.toFixed(4)),
    decisionThreshold: model.decisionThreshold,
    attentionWeights: fwd.attnWeights.map((w) => Number(w.toFixed(4))),
    topFeatures: contributions.slice(0, 6),
    latencyMs: Number(Math.max(0.4, performance.now() - tStart).toFixed(2)),
  };
}

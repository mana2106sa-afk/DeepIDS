import type {
  ScatterProjectionPoint,
  SmoteEnnConfig,
  SmoteEnnResult,
} from '../../src/types/deepids.ts';

export interface BalancedSplitData {
  result: SmoteEnnResult;
  trainX: number[][];
  trainY: number[];
  testX: number[][];
  testY: number[];
  testSubtypes: string[];
  trainRawIndices: number[];
  testRawIndices: number[];
}

function euclideanDistanceSq(a: number[], b: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return sum;
}

function createRng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function compute2DPca(
  vectors: number[][]
): { coords: Array<[number, number]>; varianceRatio: [number, number] } {
  if (vectors.length === 0 || vectors[0].length === 0) {
    return { coords: [], varianceRatio: [0.5, 0.5] };
  }
  const n = vectors.length;
  const d = vectors[0].length;

  // Mean center
  const mean = new Array(d).fill(0);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) mean[j] += vectors[i][j];
  }
  for (let j = 0; j < d; j++) mean[j] /= n;

  const centered = vectors.map((v) => v.map((val, j) => val - mean[j]));

  // Covariance matrix C = (1/n) * X^T X
  const cov: number[][] = Array.from({ length: d }, () => new Array(d).fill(0));
  for (let i = 0; i < n; i++) {
    const row = centered[i];
    for (let j = 0; j < d; j++) {
      const rj = row[j];
      for (let k = j; k < d; k++) {
        cov[j][k] += rj * row[k];
      }
    }
  }
  let totalVar = 0;
  for (let j = 0; j < d; j++) {
    for (let k = j; k < d; k++) {
      cov[j][k] /= Math.max(1, n - 1);
      cov[k][j] = cov[j][k];
    }
    totalVar += cov[j][j];
  }

  const powerIteration = (mat: number[][], seed: number): { vec: number[]; eig: number } => {
    const rng = createRng(seed);
    let v = Array.from({ length: d }, () => rng() - 0.5);
    const norm = (arr: number[]) => Math.sqrt(arr.reduce((a, b) => a + b * b, 0)) || 1;
    let nv = norm(v);
    v = v.map((x) => x / nv);

    for (let iter = 0; iter < 35; iter++) {
      const next = new Array(d).fill(0);
      for (let r = 0; r < d; r++) {
        let s = 0;
        for (let c = 0; c < d; c++) s += mat[r][c] * v[c];
        next[r] = s;
      }
      nv = norm(next);
      v = next.map((x) => x / nv);
    }

    let eig = 0;
    for (let r = 0; r < d; r++) {
      let mv = 0;
      for (let c = 0; c < d; c++) mv += mat[r][c] * v[c];
      eig += v[r] * mv;
    }
    return { vec: v, eig: Math.max(0, eig) };
  };

  const pc1 = powerIteration(cov, 42);
  // Deflate covariance matrix for PC2
  const cov2 = cov.map((row, r) =>
    row.map((val, c) => val - pc1.eig * pc1.vec[r] * pc1.vec[c])
  );
  const pc2 =
    d > 1 ? powerIteration(cov2, 99) : { vec: new Array(d).fill(0), eig: 0 };

  const coords: Array<[number, number]> = centered.map((row) => {
    let x = 0;
    let y = 0;
    for (let j = 0; j < d; j++) {
      x += row[j] * pc1.vec[j];
      y += row[j] * pc2.vec[j];
    }
    return [Number(x.toFixed(3)), Number(y.toFixed(3))];
  });

  const denom = totalVar > 1e-8 ? totalVar : 1;
  return {
    coords,
    varianceRatio: [
      Number(Math.min(0.99, pc1.eig / denom).toFixed(3)),
      Number(Math.min(0.99, pc2.eig / denom).toFixed(3)),
    ],
  };
}

export function runSmoteEnn(
  X: number[][],
  y: number[],
  subtypes: string[],
  config: SmoteEnnConfig
): BalancedSplitData {
  const rng = createRng(202612);
  const n = X.length;

  // Chronological block-aware stratified split so sequential patterns remain intact
  // Take contiguous blocks from normal & attack segments for test split (~testSplitRatio)
  const blockSize = Math.max(12, Math.round(n / 10));
  const testMask = new Array<boolean>(n).fill(false);
  const targetTestCount = Math.round(n * config.testSplitRatio);
  let testSelected = 0;

  // Pick every 4th block into test set so both attack bursts and normal flows appear in test
  for (let start = Math.floor(blockSize * 1.5); start < n && testSelected < targetTestCount; start += blockSize * 3) {
    for (let i = start; i < Math.min(n, start + blockSize) && testSelected < targetTestCount; i++) {
      testMask[i] = true;
      testSelected++;
    }
  }

  // Ensure test set has minority samples; if sparse, include an attack segment
  let testAttackCount = 0;
  for (let i = 0; i < n; i++) {
    if (testMask[i] && y[i] === 1) testAttackCount++;
  }
  if (testAttackCount < 8) {
    for (let i = 0; i < n && testAttackCount < 15; i++) {
      if (!testMask[i] && y[i] === 1) {
        testMask[i] = true;
        testAttackCount++;
      }
    }
  }

  const origTrainX: number[][] = [];
  const origTrainY: number[] = [];
  const origTrainSubtypes: string[] = [];
  const trainRawIndices: number[] = [];

  const testX: number[][] = [];
  const testY: number[] = [];
  const testSubtypes: string[] = [];
  const testRawIndices: number[] = [];

  for (let i = 0; i < n; i++) {
    if (testMask[i]) {
      testX.push(X[i]);
      testY.push(y[i]);
      testSubtypes.push(subtypes[i]);
      testRawIndices.push(i);
    } else {
      origTrainX.push(X[i]);
      origTrainY.push(y[i]);
      origTrainSubtypes.push(subtypes[i]);
      trainRawIndices.push(i);
    }
  }

  const normalTrainIndices: number[] = [];
  const attackTrainIndices: number[] = [];
  for (let i = 0; i < origTrainY.length; i++) {
    if (origTrainY[i] === 0) normalTrainIndices.push(i);
    else attackTrainIndices.push(i);
  }

  const trainBeforeNormal = normalTrainIndices.length;
  const trainBeforeAttack = attackTrainIndices.length;

  const testNormal = testY.filter((v) => v === 0).length;
  const testAttack = testY.filter((v) => v === 1).length;

  // Step 1: SMOTE on minority (attack) class in training split only
  const desiredMinorityTotal = Math.max(
    trainBeforeAttack,
    Math.round(trainBeforeNormal * config.targetRatio)
  );
  const toGenerate = Math.max(0, desiredMinorityTotal - trainBeforeAttack);

  const smoteVectors: number[][] = [];
  const k = Math.max(1, Math.min(config.kNeighbors, Math.max(1, attackTrainIndices.length - 1)));

  if (attackTrainIndices.length >= 2 && toGenerate > 0) {
    // Precompute k-NN for each minority sample
    const minorityNeighbors: number[][] = attackTrainIndices.map((idxA) => {
      const dists: Array<{ idx: number; dist: number }> = [];
      for (const idxB of attackTrainIndices) {
        if (idxA === idxB) continue;
        dists.push({ idx: idxB, dist: euclideanDistanceSq(origTrainX[idxA], origTrainX[idxB]) });
      }
      dists.sort((a, b) => a.dist - b.dist);
      return dists.slice(0, k).map((d) => d.idx);
    });

    for (let s = 0; s < toGenerate; s++) {
      const pos = s % attackTrainIndices.length;
      const baseIdx = attackTrainIndices[pos];
      const neighbors = minorityNeighbors[pos];
      const nnIdx = neighbors[Math.floor(rng() * neighbors.length)] ?? baseIdx;
      const gap = rng();
      const baseVec = origTrainX[baseIdx];
      const nnVec = origTrainX[nnIdx];
      const synth = baseVec.map((val, f) =>
        Number((val + gap * (nnVec[f] - val)).toFixed(6))
      );
      smoteVectors.push(synth);
    }
  }

  // Combined dataset before ENN
  const combinedX: number[][] = [...origTrainX, ...smoteVectors];
  const combinedY: number[] = [
    ...origTrainY,
    ...new Array(smoteVectors.length).fill(1),
  ];
  const isSyntheticFlags: boolean[] = [
    ...new Array(origTrainX.length).fill(false),
    ...new Array(smoteVectors.length).fill(true),
  ];
  const combinedSubtypes: string[] = [
    ...origTrainSubtypes,
    ...new Array(smoteVectors.length).fill('SMOTE-Synthetic'),
  ];

  // Step 2: Edited Nearest Neighbors (ENN) cleaning
  const keepMask = new Array<boolean>(combinedX.length).fill(true);
  let ennRemovedNormal = 0;
  let ennRemovedAttack = 0;

  if (config.enableEnn && combinedX.length > config.ennNeighbors + 1) {
    const kEnn = Math.max(1, Math.min(7, config.ennNeighbors));
    for (let i = 0; i < combinedX.length; i++) {
      if (config.ennMode === 'majority' && combinedY[i] === 1) {
        continue;
      }
      // Find kEnn nearest neighbors (excluding i)
      const nearest: Array<{ label: number; dist: number }> = [];
      for (let j = 0; j < combinedX.length; j++) {
        if (i === j) continue;
        const d = euclideanDistanceSq(combinedX[i], combinedX[j]);
        if (nearest.length < kEnn) {
          nearest.push({ label: combinedY[j], dist: d });
          if (nearest.length === kEnn) nearest.sort((a, b) => a.dist - b.dist);
        } else if (d < nearest[nearest.length - 1].dist) {
          nearest[nearest.length - 1] = { label: combinedY[j], dist: d };
          nearest.sort((a, b) => a.dist - b.dist);
        }
      }

      let atkVotes = 0;
      for (const nb of nearest) {
        if (nb.label === 1) atkVotes++;
      }
      const majorityVote = atkVotes > kEnn / 2 ? 1 : 0;
      if (majorityVote !== combinedY[i]) {
        keepMask[i] = false;
        if (combinedY[i] === 0) ennRemovedNormal++;
        else ennRemovedAttack++;
      }
    }
  }

  const finalTrainX: number[][] = [];
  const finalTrainY: number[] = [];
  for (let i = 0; i < combinedX.length; i++) {
    if (keepMask[i]) {
      finalTrainX.push(combinedX[i]);
      finalTrainY.push(combinedY[i]);
    }
  }

  const trainAfterNormal = finalTrainY.filter((v) => v === 0).length;
  const trainAfterAttack = finalTrainY.filter((v) => v === 1).length;

  // Step 3: 2D PCA Projection for interactive scatter plot (subsample to <= 420 points cleanly)
  const pcaResult = compute2DPca(combinedX);
  const projectionPoints: ScatterProjectionPoint[] = [];
  const maxVizPoints = 420;
  const step = Math.max(1, Math.floor(combinedX.length / maxVizPoints));

  for (let i = 0; i < combinedX.length; i++) {
    // Always include removed ENN points & balanced sample of others up to maxVizPoints
    const removed = !keepMask[i];
    if (!removed && i % step !== 0) continue;
    if (projectionPoints.length >= maxVizPoints) break;

    let category: ScatterProjectionPoint['category'];
    if (removed) {
      category = 'enn_removed';
    } else if (isSyntheticFlags[i]) {
      category = 'smote_synthetic';
    } else if (combinedY[i] === 1) {
      category = 'original_attack';
    } else {
      category = 'original_normal';
    }

    projectionPoints.push({
      x: pcaResult.coords[i][0],
      y: pcaResult.coords[i][1],
      category,
      subtype: combinedSubtypes[i],
    });
  }

  const imbalanceBefore =
    trainBeforeAttack > 0 ? Number((trainBeforeNormal / trainBeforeAttack).toFixed(2)) : trainBeforeNormal;
  const imbalanceAfter =
    trainAfterAttack > 0
      ? Number((Math.max(trainAfterNormal, trainAfterAttack) / Math.min(trainAfterNormal, trainAfterAttack)).toFixed(2))
      : trainAfterNormal;

  return {
    result: {
      trainBeforeNormal,
      trainBeforeAttack,
      testNormal,
      testAttack,
      smoteGenerated: smoteVectors.length,
      ennRemovedNormal,
      ennRemovedAttack,
      trainAfterNormal,
      trainAfterAttack,
      imbalanceBefore,
      imbalanceAfter,
      projectionPoints,
      pcaExplainedVariance: pcaResult.varianceRatio,
    },
    trainX: finalTrainX,
    trainY: finalTrainY,
    testX,
    testY,
    testSubtypes,
    trainRawIndices,
    testRawIndices,
  };
}

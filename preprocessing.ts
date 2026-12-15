import type {
  DatasetSummary,
  FeatureStatDelta,
  PreprocessConfig,
  PreprocessResult,
  RawFlowRecord,
  RawFlowValue,
  ScalerType,
} from '../../src/types/deepids.ts';
import { isAttackLabel } from '../datasets.ts';

export interface FittedFeatureEncoder {
  kind: 'numeric' | 'frequency' | 'onehot';
  sourceColumn: string;
  targetCategory?: string;
  medianValue?: number;
  freqMap?: Record<string, number>;
  mean: number;
  std: number;
  min: number;
  max: number;
}

export interface PreprocessedDataset {
  result: PreprocessResult;
  X: number[][];
  y: number[];
  subtypes: string[];
  rawCleanedRows: RawFlowRecord[];
  featureNames: string[];
  scaler: ScalerType;
  encoders: FittedFeatureEncoder[];
  categoricalColumns: string[];
}

function parseFiniteNumber(val: RawFlowValue): number | null {
  if (val === null || val === undefined) return null;
  if (typeof val === 'number') {
    return Number.isFinite(val) ? val : null;
  }
  const s = String(val).trim();
  if (!s) return null;
  const lower = s.toLowerCase();
  if (lower === 'nan' || lower === 'inf' || lower === 'infinity' || lower === '-infinity') {
    return null;
  }
  const parsed = Number(s);
  return Number.isFinite(parsed) ? parsed : null;
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
}

export function runPreprocessing(
  rows: RawFlowRecord[],
  summary: DatasetSummary,
  config: PreprocessConfig
): PreprocessedDataset {
  const originalRows = rows.length;
  const targetCol = summary.targetColumn;

  // 1. Deduplication
  let workingRows = rows;
  let duplicatesRemoved = 0;
  if (config.dropDuplicates) {
    const seen = new Set<string>();
    const deduped: RawFlowRecord[] = [];
    for (const row of rows) {
      const key = JSON.stringify(row);
      if (seen.has(key)) {
        duplicatesRemoved++;
      } else {
        seen.add(key);
        deduped.push(row);
      }
    }
    workingRows = deduped;
  }

  // 2. Column selection
  const droppedColumns: string[] = [];
  const activeColumns = summary.columns.filter((col) => {
    if (col.name === targetCol) return false;
    if (config.dropIdentifiers && col.type === 'identifier') {
      droppedColumns.push(col.name);
      return false;
    }
    if (col.uniqueCount <= 1) {
      droppedColumns.push(col.name);
      return false;
    }
    if (config.selectedFeatures && config.selectedFeatures.length > 0) {
      if (!config.selectedFeatures.includes(col.name)) {
        droppedColumns.push(col.name);
        return false;
      }
    }
    return true;
  });

  if (activeColumns.length === 0) {
    throw new Error('At least one non-constant feature column must remain after preprocessing.');
  }

  // 3. Handle missing and infinity values
  let missingImputed = 0;
  let infinitiesFixed = 0;

  const numericColMedians = new Map<string, number>();
  const categoricalColModes = new Map<string, string>();

  for (const col of activeColumns) {
    if (col.type === 'numeric') {
      const validNums: number[] = [];
      for (const r of workingRows) {
        const n = parseFiniteNumber(r[col.name]);
        if (n !== null) validNums.push(n);
      }
      numericColMedians.set(col.name, median(validNums));
    } else {
      const counts = new Map<string, number>();
      for (const r of workingRows) {
        const v = r[col.name];
        if (v !== null && v !== undefined && String(v).trim() !== '') {
          const s = String(v).trim();
          counts.set(s, (counts.get(s) ?? 0) + 1);
        }
      }
      let mode = 'UNKNOWN';
      let best = -1;
      for (const [k, c] of counts.entries()) {
        if (c > best) {
          best = c;
          mode = k;
        }
      }
      categoricalColModes.set(col.name, mode);
    }
  }

  const cleanedRows: RawFlowRecord[] = [];
  for (const r of workingRows) {
    let rowHasInvalid = false;
    const copy: RawFlowRecord = { ...r };

    for (const col of activeColumns) {
      const raw = copy[col.name];
      if (col.type === 'numeric') {
        const str = raw === null || raw === undefined ? '' : String(raw).trim().toLowerCase();
        const isInf = str === 'infinity' || str === '-infinity' || str === 'inf' || str === 'nan';
        const parsed = parseFiniteNumber(raw);
        if (parsed === null) {
          if (config.missingStrategy === 'drop') {
            rowHasInvalid = true;
            break;
          }
          if (isInf) infinitiesFixed++;
          else missingImputed++;
          copy[col.name] = numericColMedians.get(col.name) ?? 0;
        } else {
          copy[col.name] = parsed;
        }
      } else {
        if (raw === null || raw === undefined || String(raw).trim() === '') {
          if (config.missingStrategy === 'drop') {
            rowHasInvalid = true;
            break;
          }
          missingImputed++;
          copy[col.name] = categoricalColModes.get(col.name) ?? 'UNKNOWN';
        } else {
          copy[col.name] = String(raw).trim();
        }
      }
    }

    if (!rowHasInvalid) {
      cleanedRows.push(copy);
    }
  }

  if (cleanedRows.length < 20) {
    throw new Error('Too few rows remain after dropping missing entries. Switch strategy to Median Imputation.');
  }

  // 4. Encode categorical columns & extract raw numeric matrix
  const encodedCategoricalColumns: string[] = [];
  const encoders: FittedFeatureEncoder[] = [];
  const rawMatrix: number[][] = cleanedRows.map(() => []);

  for (const col of activeColumns) {
    if (col.type === 'numeric') {
      const med = numericColMedians.get(col.name) ?? 0;
      encoders.push({
        kind: 'numeric',
        sourceColumn: col.name,
        medianValue: med,
        mean: 0,
        std: 1,
        min: 0,
        max: 1,
      });
      for (let i = 0; i < cleanedRows.length; i++) {
        rawMatrix[i].push(Number(cleanedRows[i][col.name]));
      }
    } else {
      encodedCategoricalColumns.push(col.name);
      const freqCounts = new Map<string, number>();
      for (const r of cleanedRows) {
        const key = String(r[col.name]);
        freqCounts.set(key, (freqCounts.get(key) ?? 0) + 1);
      }

      if (config.encoding === 'onehot' && freqCounts.size <= 8) {
        const categories = Array.from(freqCounts.keys()).sort();
        for (const cat of categories) {
          encoders.push({
            kind: 'onehot',
            sourceColumn: col.name,
            targetCategory: cat,
            mean: 0,
            std: 1,
            min: 0,
            max: 1,
          });
          for (let i = 0; i < cleanedRows.length; i++) {
            rawMatrix[i].push(String(cleanedRows[i][col.name]) === cat ? 1 : 0);
          }
        }
      } else {
        // Frequency / ordinal-by-frequency encoding
        const freqMap: Record<string, number> = {};
        const total = cleanedRows.length;
        for (const [k, c] of freqCounts.entries()) {
          freqMap[k] = Number((c / total).toFixed(6));
        }
        encoders.push({
          kind: 'frequency',
          sourceColumn: col.name,
          freqMap,
          mean: 0,
          std: 1,
          min: 0,
          max: 1,
        });
        for (let i = 0; i < cleanedRows.length; i++) {
          const val = String(cleanedRows[i][col.name]);
          rawMatrix[i].push(freqMap[val] ?? 0);
        }
      }
    }
  }

  // 5. Fit Scaler (StandardScaler or MinMaxScaler) & normalize
  const numFeatures = encoders.length;
  const featureNames = encoders.map((e) =>
    e.kind === 'onehot' ? `${e.sourceColumn}=${e.targetCategory}` : e.sourceColumn
  );
  const featureStats: FeatureStatDelta[] = [];
  const X: number[][] = cleanedRows.map(() => new Array(numFeatures).fill(0));

  for (let f = 0; f < numFeatures; f++) {
    let sum = 0;
    let minVal = Infinity;
    let maxVal = -Infinity;
    for (let i = 0; i < cleanedRows.length; i++) {
      const v = rawMatrix[i][f];
      sum += v;
      if (v < minVal) minVal = v;
      if (v > maxVal) maxVal = v;
    }
    const meanVal = sum / cleanedRows.length;
    let sqDiff = 0;
    for (let i = 0; i < cleanedRows.length; i++) {
      const d = rawMatrix[i][f] - meanVal;
      sqDiff += d * d;
    }
    const stdVal = Math.sqrt(sqDiff / Math.max(1, cleanedRows.length)) || 1e-6;

    encoders[f].mean = meanVal;
    encoders[f].std = stdVal;
    encoders[f].min = minVal;
    encoders[f].max = maxVal;

    const range = maxVal - minVal || 1e-6;
    let normSum = 0;
    let normMin = Infinity;
    let normMax = -Infinity;

    for (let i = 0; i < cleanedRows.length; i++) {
      const raw = rawMatrix[i][f];
      const scaled =
        config.scaler === 'standard'
          ? (raw - meanVal) / stdVal
          : (raw - minVal) / range;
      X[i][f] = Number(scaled.toFixed(6));
      normSum += scaled;
      if (scaled < normMin) normMin = scaled;
      if (scaled > normMax) normMax = scaled;
    }

    const normMean = normSum / cleanedRows.length;
    let normSq = 0;
    for (let i = 0; i < cleanedRows.length; i++) {
      const d = X[i][f] - normMean;
      normSq += d * d;
    }
    const normStd = Math.sqrt(normSq / Math.max(1, cleanedRows.length));

    featureStats.push({
      feature: featureNames[f],
      rawMean: Number(meanVal.toFixed(3)),
      rawStd: Number(stdVal.toFixed(3)),
      rawMin: Number(minVal.toFixed(3)),
      rawMax: Number(maxVal.toFixed(3)),
      normMean: Number(normMean.toFixed(3)),
      normStd: Number(normStd.toFixed(3)),
      normMin: Number(normMin.toFixed(3)),
      normMax: Number(normMax.toFixed(3)),
    });
  }

  // 6. Encode target labels (0 = NORMAL, 1 = ATTACK)
  const y: number[] = [];
  const subtypes: string[] = [];
  let normalCount = 0;
  let attackCount = 0;

  for (const r of cleanedRows) {
    const rawTarget = r[targetCol];
    const isAtk = isAttackLabel(rawTarget);
    y.push(isAtk ? 1 : 0);
    subtypes.push(rawTarget === null || rawTarget === undefined ? 'Unknown' : String(rawTarget).trim());
    if (isAtk) attackCount++;
    else normalCount++;
  }

  // Build normalized preview rows
  const previewCount = Math.min(10, cleanedRows.length);
  const normalizedPreview: Array<Record<string, number | string>> = [];
  for (let i = 0; i < previewCount; i++) {
    const rowObj: Record<string, number | string> = {
      Target: y[i] === 1 ? `ATTACK (${subtypes[i]})` : 'NORMAL',
    };
    const showCols = Math.min(6, featureNames.length);
    for (let f = 0; f < showCols; f++) {
      rowObj[featureNames[f]] = Number(X[i][f].toFixed(3));
    }
    normalizedPreview.push(rowObj);
  }

  return {
    result: {
      originalRows,
      cleanedRows: cleanedRows.length,
      duplicatesRemoved,
      missingImputed,
      infinitiesFixed,
      droppedColumns,
      encodedCategoricalColumns,
      featureNames,
      scaler: config.scaler,
      normalCount,
      attackCount,
      featureStats,
      normalizedPreview,
    },
    X,
    y,
    subtypes,
    rawCleanedRows: cleanedRows,
    featureNames,
    scaler: config.scaler,
    encoders,
    categoricalColumns: encodedCategoricalColumns,
  };
}

export function transformSingleFlow(
  flow: RawFlowRecord,
  encoders: FittedFeatureEncoder[],
  scaler: ScalerType
): number[] {
  return encoders.map((enc) => {
    let rawVal = 0;
    const input = flow[enc.sourceColumn];
    if (enc.kind === 'numeric') {
      const parsed = parseFiniteNumber(input);
      rawVal = parsed !== null ? parsed : enc.medianValue ?? enc.mean;
    } else if (enc.kind === 'onehot') {
      rawVal = String(input ?? '').trim() === enc.targetCategory ? 1 : 0;
    } else {
      const key = String(input ?? '').trim();
      rawVal = enc.freqMap?.[key] ?? 0.05;
    }

    if (scaler === 'standard') {
      return (rawVal - enc.mean) / (enc.std || 1e-6);
    }
    const range = enc.max - enc.min || 1e-6;
    return (rawVal - enc.min) / range;
  });
}

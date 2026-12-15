import express from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import {
  DATASET_PRESET_INFO,
  generatePresetDataset,
  isAttackLabel,
  parseCsvText,
} from './server/datasets.ts';
import {
  runPreprocessing,
  transformSingleFlow,
  type PreprocessedDataset,
} from './server/ml/preprocessing.ts';
import { runSmoteEnn, type BalancedSplitData } from './server/ml/smoteEnn.ts';
import {
  predictFlowSequence,
  trainBiLstmAttention,
  type TrainedBiLstmModel,
} from './server/ml/bilstmAttention.ts';
import type {
  BatchPredictionRow,
  DatasetPresetId,
  DatasetSummary,
  PipelineSessionSnapshot,
  PreprocessConfig,
  RawFlowRecord,
  SmoteEnnConfig,
  TrainConfig,
} from './src/types/deepids.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

interface ServerPipelineState {
  datasetSummary: DatasetSummary | null;
  rawRows: RawFlowRecord[];
  preprocessed: PreprocessedDataset | null;
  balanced: BalancedSplitData | null;
  model: TrainedBiLstmModel | null;
  trainingResult: PipelineSessionSnapshot['training'];
}

const state: ServerPipelineState = {
  datasetSummary: null,
  rawRows: [],
  preprocessed: null,
  balanced: null,
  model: null,
  trainingResult: null,
};

function getSessionSnapshot(): PipelineSessionSnapshot {
  return {
    dataset: state.datasetSummary,
    preprocess: state.preprocessed?.result ?? null,
    smoteEnn: state.balanced?.result ?? null,
    training: state.trainingResult,
  };
}

function resetDownstreamFromDataset() {
  state.preprocessed = null;
  state.balanced = null;
  state.model = null;
  state.trainingResult = null;
}

function resetDownstreamFromPreprocess() {
  state.balanced = null;
  state.model = null;
  state.trainingResult = null;
}

function resetDownstreamFromBalance() {
  state.model = null;
  state.trainingResult = null;
}

// Preload CICIDS-2017 default dataset at startup so the session starts ready if desired,
// or let user load/upload explicitly—let's keep initial dataset null so Dataset Upload is clear,
// OR load presets in 1 click! Actually, starting clean with presets clearly selectable makes the flow explicit,
// while also allowing 1-click "Run Full Pipeline" to auto-load CICIDS-2017 if none is loaded yet.

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '15mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, service: 'DeepIDS' });
  });

  app.get('/api/presets', (_req, res) => {
    res.json({ presets: DATASET_PRESET_INFO });
  });

  app.get('/api/session', (_req, res) => {
    res.json(getSessionSnapshot());
  });

  app.post('/api/dataset/preset', (req, res) => {
    try {
      const presetId = (req.body?.presetId ?? 'cicids2017') as DatasetPresetId;
      if (!DATASET_PRESET_INFO[presetId]) {
        res.status(400).json({ error: `Unknown preset dataset: ${String(presetId)}` });
        return;
      }
      const bundle = generatePresetDataset(presetId);
      state.datasetSummary = bundle.summary;
      state.rawRows = bundle.rows;
      resetDownstreamFromDataset();
      res.json({ dataset: bundle.summary, session: getSessionSnapshot() });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load preset.' });
    }
  });

  app.post('/api/dataset/upload', (req, res) => {
    try {
      const { csvText, fileName } = req.body as { csvText?: string; fileName?: string };
      if (!csvText || typeof csvText !== 'string') {
        res.status(400).json({ error: 'Missing CSV text payload.' });
        return;
      }
      const bundle = parseCsvText(csvText, fileName || 'uploaded_traffic.csv');
      state.datasetSummary = bundle.summary;
      state.rawRows = bundle.rows;
      resetDownstreamFromDataset();
      res.json({ dataset: bundle.summary, session: getSessionSnapshot() });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Invalid CSV file.' });
    }
  });

  app.post('/api/preprocess', (req, res) => {
    try {
      if (!state.datasetSummary || state.rawRows.length === 0) {
        res.status(400).json({ error: 'Please load or upload a dataset before preprocessing.' });
        return;
      }
      const config: PreprocessConfig = {
        scaler: req.body?.scaler === 'minmax' ? 'minmax' : 'standard',
        missingStrategy: req.body?.missingStrategy === 'drop' ? 'drop' : 'median',
        encoding: req.body?.encoding === 'onehot' ? 'onehot' : 'frequency',
        dropDuplicates: req.body?.dropDuplicates !== false,
        dropIdentifiers: req.body?.dropIdentifiers !== false,
        selectedFeatures: Array.isArray(req.body?.selectedFeatures)
          ? req.body.selectedFeatures
          : undefined,
      };
      const preprocessed = runPreprocessing(state.rawRows, state.datasetSummary, config);
      state.preprocessed = preprocessed;
      resetDownstreamFromPreprocess();
      res.json({ preprocess: preprocessed.result, session: getSessionSnapshot() });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Preprocessing failed.' });
    }
  });

  app.post('/api/smote-enn', (req, res) => {
    try {
      if (!state.preprocessed) {
        res.status(400).json({ error: 'Please run Data Preprocessing before SMOTE-ENN balancing.' });
        return;
      }
      const config: SmoteEnnConfig = {
        kNeighbors: Math.max(1, Math.min(10, Number(req.body?.kNeighbors ?? 5))),
        targetRatio: Math.max(0.3, Math.min(1.0, Number(req.body?.targetRatio ?? 1.0))),
        ennNeighbors: Math.max(1, Math.min(7, Number(req.body?.ennNeighbors ?? 3))),
        enableEnn: req.body?.enableEnn !== false,
        ennMode: req.body?.ennMode === 'majority' ? 'majority' : 'all',
        testSplitRatio: Math.max(0.15, Math.min(0.4, Number(req.body?.testSplitRatio ?? 0.25))),
      };
      const balanced = runSmoteEnn(
        state.preprocessed.X,
        state.preprocessed.y,
        state.preprocessed.subtypes,
        config
      );
      state.balanced = balanced;
      resetDownstreamFromBalance();
      res.json({ smoteEnn: balanced.result, session: getSessionSnapshot() });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'SMOTE-ENN balancing failed.' });
    }
  });

  app.post('/api/train', (req, res) => {
    try {
      if (!state.preprocessed || !state.balanced) {
        res.status(400).json({
          error: 'Please complete Data Preprocessing and SMOTE-ENN balancing before training.',
        });
        return;
      }
      const config: TrainConfig = {
        windowSize: Math.max(3, Math.min(12, Number(req.body?.windowSize ?? 6))),
        hiddenUnits: Math.max(6, Math.min(24, Number(req.body?.hiddenUnits ?? 12))),
        epochs: Math.max(5, Math.min(35, Number(req.body?.epochs ?? 16))),
        learningRate: Math.max(0.001, Math.min(0.05, Number(req.body?.learningRate ?? 0.012))),
        batchSize: Math.max(8, Math.min(64, Number(req.body?.batchSize ?? 24))),
        validationSplit: Math.max(0.1, Math.min(0.35, Number(req.body?.validationSplit ?? 0.2))),
        focalGamma: Math.max(0, Math.min(5, Number(req.body?.focalGamma ?? 2.0))),
        focalAlpha: Math.max(0.1, Math.min(0.95, Number(req.body?.focalAlpha ?? 0.75))),
      };

      const trained = trainBiLstmAttention(
        state.balanced.trainX,
        state.balanced.trainY,
        state.balanced.testX,
        state.balanced.testY,
        state.balanced.testSubtypes,
        state.preprocessed.rawCleanedRows,
        state.balanced.testRawIndices,
        state.preprocessed.featureNames,
        config
      );
      state.model = trained.model;
      state.trainingResult = trained.result;
      res.json({ training: trained.result, session: getSessionSnapshot() });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Model training failed.' });
    }
  });

  app.post('/api/run-all', (req, res) => {
    try {
      if (!state.datasetSummary || state.rawRows.length === 0) {
        const presetId = (req.body?.presetId ?? 'cicids2017') as DatasetPresetId;
        const bundle = generatePresetDataset(
          DATASET_PRESET_INFO[presetId] ? presetId : 'cicids2017'
        );
        state.datasetSummary = bundle.summary;
        state.rawRows = bundle.rows;
        resetDownstreamFromDataset();
      }

      if (!state.preprocessed) {
        state.preprocessed = runPreprocessing(state.rawRows, state.datasetSummary!, {
          scaler: 'standard',
          missingStrategy: 'median',
          encoding: 'frequency',
          dropDuplicates: true,
          dropIdentifiers: true,
        });
      }

      if (!state.balanced) {
        state.balanced = runSmoteEnn(
          state.preprocessed.X,
          state.preprocessed.y,
          state.preprocessed.subtypes,
          {
            kNeighbors: 5,
            targetRatio: 1.0,
            ennNeighbors: 3,
            enableEnn: true,
            ennMode: 'all',
            testSplitRatio: 0.25,
          }
        );
      }

      const trained = trainBiLstmAttention(
        state.balanced.trainX,
        state.balanced.trainY,
        state.balanced.testX,
        state.balanced.testY,
        state.balanced.testSubtypes,
        state.preprocessed.rawCleanedRows,
        state.balanced.testRawIndices,
        state.preprocessed.featureNames,
        {
          windowSize: 6,
          hiddenUnits: 12,
          epochs: 16,
          learningRate: 0.012,
          batchSize: 24,
          validationSplit: 0.2,
          focalGamma: 2.0,
          focalAlpha: 0.75,
        }
      );

      state.model = trained.model;
      state.trainingResult = trained.result;
      res.json({ session: getSessionSnapshot() });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'End-to-end run failed.' });
    }
  });

  app.get('/api/sample-flows', (_req, res) => {
    if (!state.datasetSummary || !state.preprocessed) {
      res.json({ samples: [], editableColumns: [] });
      return;
    }
    const targetCol = state.datasetSummary.targetColumn;
    const rows = state.preprocessed.rawCleanedRows;
    const picked: Array<{ title: string; groundTruth: 'NORMAL' | 'ATTACK'; subtype: string; flow: RawFlowRecord }> = [];
    const seenSubtypes = new Set<string>();

    // Pick 1 Normal sample + up to 4 distinct Attack subtype samples
    for (let i = 0; i < rows.length && picked.length < 5; i++) {
      const r = rows[i];
      const lbl = String(r[targetCol] ?? 'Normal');
      const isAtk = isAttackLabel(lbl);
      if (!isAtk && !seenSubtypes.has('NORMAL')) {
        seenSubtypes.add('NORMAL');
        picked.push({
          title: `Normal Traffic (${lbl})`,
          groundTruth: 'NORMAL',
          subtype: lbl,
          flow: { ...r },
        });
      } else if (isAtk && !seenSubtypes.has(lbl)) {
        seenSubtypes.add(lbl);
        picked.push({
          title: `Attack Signature: ${lbl}`,
          groundTruth: 'ATTACK',
          subtype: lbl,
          flow: { ...r },
        });
      }
    }

    const editableColumns = state.datasetSummary.columns.filter(
      (c) =>
        c.name !== targetCol &&
        !state.preprocessed!.result.droppedColumns.includes(c.name)
    );

    res.json({ samples: picked, editableColumns });
  });

  app.post('/api/predict', (req, res) => {
    try {
      if (!state.model || !state.preprocessed) {
        res.status(400).json({ error: 'Train the BiLSTM + Attention model before running predictions.' });
        return;
      }
      const flow = req.body?.flow as RawFlowRecord | undefined;
      if (!flow || typeof flow !== 'object') {
        res.status(400).json({ error: 'Invalid flow payload.' });
        return;
      }

      const normVec = transformSingleFlow(
        flow,
        state.preprocessed.encoders,
        state.preprocessed.scaler
      );
      const result = predictFlowSequence(state.model, normVec);
      res.json({ prediction: result });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Prediction failed.' });
    }
  });

  app.post('/api/predict/batch', (req, res) => {
    try {
      if (!state.model || !state.preprocessed || !state.balanced || !state.datasetSummary) {
        res.status(400).json({ error: 'Train the BiLSTM + Attention model before batch inference.' });
        return;
      }

      const csvText = req.body?.csvText as string | undefined;
      const targetCol = state.datasetSummary.targetColumn;
      const outRows: BatchPredictionRow[] = [];

      if (csvText && typeof csvText === 'string' && csvText.trim().length > 0) {
        const parsed = parseCsvText(csvText, 'batch_flows.csv');
        const rows = parsed.rows.slice(0, 60);
        const contextVecs: number[][] = [];
        for (let i = 0; i < rows.length; i++) {
          const vec = transformSingleFlow(
            rows[i],
            state.preprocessed.encoders,
            state.preprocessed.scaler
          );
          const pred = predictFlowSequence(state.model, vec, contextVecs);
          contextVecs.push(vec);

          const rawActual = rows[i][parsed.summary.targetColumn];
          const hasActual = rawActual !== undefined && rawActual !== null && String(rawActual) !== '';
          const actualLbl = hasActual ? (isAttackLabel(rawActual) ? 'ATTACK' : 'NORMAL') : undefined;

          const summary: Record<string, string | number> = {};
          for (const k of Object.keys(rows[i]).slice(0, 5)) {
            summary[k] = rows[i][k] ?? '—';
          }

          outRows.push({
            rowIndex: i + 1,
            label: pred.label,
            attackProbability: pred.attackProbability,
            confidence: pred.confidence,
            actualLabel: actualLbl ? `${actualLbl} (${String(rawActual)})` : undefined,
            matched: actualLbl ? actualLbl === pred.label : undefined,
            summary,
          });
        }
      } else {
        // Run batch inference across 30 held-out test flows
        const testIndices = state.balanced.testRawIndices.slice(0, 30);
        const contextVecs: number[][] = [];
        for (let i = 0; i < testIndices.length; i++) {
          const rawIdx = testIndices[i];
          const rawRow = state.preprocessed.rawCleanedRows[rawIdx];
          const vec = state.balanced.testX[i];
          const pred = predictFlowSequence(state.model, vec, contextVecs);
          contextVecs.push(vec);

          const rawActual = rawRow[targetCol];
          const actualBinary = state.balanced.testY[i] === 1 ? 'ATTACK' : 'NORMAL';
          const summary: Record<string, string | number> = {};
          for (const k of Object.keys(rawRow).slice(0, 5)) {
            if (k !== targetCol) summary[k] = rawRow[k] ?? '—';
          }

          outRows.push({
            rowIndex: i + 1,
            label: pred.label,
            attackProbability: pred.attackProbability,
            confidence: pred.confidence,
            actualLabel: `${actualBinary} (${String(rawActual)})`,
            matched: actualBinary === pred.label,
            summary,
          });
        }
      }

      res.json({ predictions: outRows });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Batch prediction failed.' });
    }
  });

  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      const indexHtml = path.join(distPath, 'index.html');
      if (fs.existsSync(indexHtml)) {
        res.sendFile(indexHtml);
      } else {
        res.status(404).send('Production build not found.');
      }
    });
  }

  const PORT = 3000;
  app.listen(PORT, '0.0.0.0', () => {
    console.log(`DeepIDS server running on http://0.0.0.0:${PORT}`);
  });
}

startServer();

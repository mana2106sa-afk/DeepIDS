import { useMemo, useState } from 'react';
import { ArrowRight, Check, Play } from 'lucide-react';
import type {
  DatasetSummary,
  EpochMetric,
  PipelineSessionSnapshot,
  PreprocessConfig,
  ScatterProjectionPoint,
  SmoteEnnConfig,
  TrainConfig,
} from '../types/deepids';

interface PipelineViewProps {
  stage: 'preprocess' | 'smote' | 'train';
  onStageChange: (stage: 'preprocess' | 'smote' | 'train') => void;
  session: PipelineSessionSnapshot;
  loadingStage: string | null;
  onRunPreprocess: (config: PreprocessConfig) => Promise<void>;
  onRunSmoteEnn: (config: SmoteEnnConfig) => Promise<void>;
  onRunTrain: (config: TrainConfig) => Promise<void>;
  onGoToDataset: () => void;
  onGoToPredict: () => void;
  onGoToEvaluation: () => void;
}

function PcaScatterChart({ points, variance }: { points: ScatterProjectionPoint[]; variance: [number, number] }) {
  const [hovered, setHovered] = useState<ScatterProjectionPoint | null>(null);
  const [filterCat, setFilterCat] = useState<'all' | ScatterProjectionPoint['category']>('all');

  const bounds = useMemo(() => {
    if (points.length === 0) return { minX: -3, maxX: 3, minY: -3, maxY: 3 };
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const p of points) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    const padX = Math.max(0.5, (maxX - minX) * 0.1);
    const padY = Math.max(0.5, (maxY - minY) * 0.1);
    return { minX: minX - padX, maxX: maxX + padX, minY: minY - padY, maxY: maxY + padY };
  }, [points]);

  const W = 680;
  const H = 330;
  const pad = 38;

  const scaleX = (x: number) =>
    pad + ((x - bounds.minX) / Math.max(1e-6, bounds.maxX - bounds.minX)) * (W - 2 * pad);
  const scaleY = (y: number) =>
    H - pad - ((y - bounds.minY) / Math.max(1e-6, bounds.maxY - bounds.minY)) * (H - 2 * pad);

  const colorMap: Record<ScatterProjectionPoint['category'], { fill: string; label: string }> = {
    original_normal: { fill: '#94A3B8', label: 'Original Normal' },
    original_attack: { fill: '#DC2626', label: 'Original Attack' },
    smote_synthetic: { fill: '#2563EB', label: 'SMOTE Synthetic' },
    enn_removed: { fill: '#D97706', label: 'ENN Removed Noise' },
  };

  const visiblePoints = filterCat === 'all' ? points : points.filter((p) => p.category === filterCat);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="text-xs font-mono text-slate-500">
          PC1 ({(variance[0] * 100).toFixed(1)}% var) vs PC2 ({(variance[1] * 100).toFixed(1)}% var)
        </div>
        <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
          {(['all', 'original_normal', 'original_attack', 'smote_synthetic', 'enn_removed'] as const).map(
            (cat) => (
              <button
                key={cat}
                type="button"
                onClick={() => setFilterCat(cat)}
                className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                  filterCat === cat
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {cat === 'all' ? 'All Points' : colorMap[cat].label}
              </button>
            )
          )}
        </div>
      </div>

      <div className="relative border border-slate-200 rounded-lg bg-slate-50/40 overflow-hidden">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto block">
          {/* Grid lines */}
          {[0.25, 0.5, 0.75].map((f) => (
            <g key={f}>
              <line
                x1={pad}
                x2={W - pad}
                y1={pad + f * (H - 2 * pad)}
                y2={pad + f * (H - 2 * pad)}
                stroke="#E2E8F0"
                strokeDasharray="3 3"
              />
              <line
                y1={pad}
                y2={H - pad}
                x1={pad + f * (W - 2 * pad)}
                x2={pad + f * (W - 2 * pad)}
                stroke="#E2E8F0"
                strokeDasharray="3 3"
              />
            </g>
          ))}
          <rect
            x={pad}
            y={pad}
            width={W - 2 * pad}
            height={H - 2 * pad}
            fill="none"
            stroke="#CBD5E1"
          />

          {visiblePoints.map((pt, idx) => {
            const cx = scaleX(pt.x);
            const cy = scaleY(pt.y);
            const isRemoved = pt.category === 'enn_removed';
            const r = pt.category === 'original_normal' ? 3 : 4;
            return (
              <g
                key={idx}
                onMouseEnter={() => setHovered(pt)}
                onMouseLeave={() => setHovered(null)}
                className="cursor-crosshair"
              >
                {isRemoved ? (
                  <g stroke={colorMap[pt.category].fill} strokeWidth="1.75">
                    <line x1={cx - 3.5} y1={cy - 3.5} x2={cx + 3.5} y2={cy + 3.5} />
                    <line x1={cx + 3.5} y1={cy - 3.5} x2={cx - 3.5} y2={cy + 3.5} />
                  </g>
                ) : (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={r}
                    fill={colorMap[pt.category].fill}
                    fillOpacity={pt.category === 'original_normal' ? 0.55 : 0.85}
                  />
                )}
              </g>
            );
          })}

          <text x={W / 2} y={H - 10} textAnchor="middle" className="text-[11px] fill-slate-500 font-mono">
            Principal Component 1
          </text>
          <text
            x={14}
            y={H / 2}
            textAnchor="middle"
            transform={`rotate(-90 14 ${H / 2})`}
            className="text-[11px] fill-slate-500 font-mono"
          >
            Principal Component 2
          </text>
        </svg>

        {hovered && (
          <div className="absolute top-3 right-3 bg-white border border-slate-200 rounded-lg px-3 py-2 text-xs shadow-sm pointer-events-none">
            <div className="font-medium text-slate-900">{colorMap[hovered.category].label}</div>
            <div className="font-mono tabular-nums text-slate-600 mt-0.5">
              Subtype: {hovered.subtype} · ({hovered.x.toFixed(2)}, {hovered.y.toFixed(2)})
            </div>
          </div>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-5 text-xs text-slate-600">
        {(['original_normal', 'original_attack', 'smote_synthetic', 'enn_removed'] as const).map((cat) => (
          <span key={cat} className="inline-flex items-center gap-1.5">
            <span
              className="w-2.5 h-2.5 rounded-full inline-block"
              style={{ backgroundColor: colorMap[cat].fill }}
            />
            {colorMap[cat].label}
          </span>
        ))}
      </div>
    </div>
  );
}

function TrainingCurvesChart({ history }: { history: EpochMetric[] }) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const W = 540;
  const H = 220;
  const padL = 44;
  const padR = 16;
  const padT = 18;
  const padB = 32;

  const maxLoss = Math.max(0.15, ...history.map((e) => Math.max(e.trainLoss, e.valLoss))) * 1.1;
  const xPos = (idx: number) =>
    padL + (idx / Math.max(1, history.length - 1)) * (W - padL - padR);
  const yLoss = (val: number) =>
    H - padB - (val / Math.max(1e-6, maxLoss)) * (H - padT - padB);
  const yPct = (val: number) =>
    H - padB - (Math.max(0, Math.min(100, val)) / 100) * (H - padT - padB);

  const buildPath = (pts: Array<[number, number]>) =>
    pts.map(([x, y], i) => `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`).join(' ');

  const hovered = hoverIdx !== null ? history[hoverIdx] : null;

  return (
    <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
      {/* Focal Loss Curve */}
      <div className="space-y-2">
        <div className="flex items-center justify-between text-xs">
          <span className="font-medium text-slate-900">Focal Loss Convergence</span>
          <span className="font-mono text-slate-500">Solid: Train · Dashed: Val</span>
        </div>
        <div className="border border-slate-200 rounded-lg bg-slate-50/40 relative">
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto block">
            {[0, 0.5, 1].map((t) => {
              const y = padT + t * (H - padT - padB);
              const val = maxLoss * (1 - t);
              return (
                <g key={t}>
                  <line x1={padL} x2={W - padR} y1={y} y2={y} stroke="#E2E8F0" />
                  <text x={padL - 6} y={y + 3} textAnchor="end" className="text-[10px] fill-slate-500 font-mono">
                    {val.toFixed(2)}
                  </text>
                </g>
              );
            })}
            <path
              d={buildPath(history.map((e, i) => [xPos(i), yLoss(e.trainLoss)]))}
              fill="none"
              stroke="#1D4ED8"
              strokeWidth="2"
            />
            <path
              d={buildPath(history.map((e, i) => [xPos(i), yLoss(e.valLoss)]))}
              fill="none"
              stroke="#D97706"
              strokeWidth="2"
              strokeDasharray="5 3"
            />
            {hoverIdx !== null && (
              <line
                x1={xPos(hoverIdx)}
                x2={xPos(hoverIdx)}
                y1={padT}
                y2={H - padB}
                stroke="#94A3B8"
                strokeDasharray="2 2"
              />
            )}
            {history.map((e, i) => (
              <rect
                key={e.epoch}
                x={xPos(i) - 12}
                y={padT}
                width={24}
                height={H - padT - padB}
                fill="transparent"
                className="cursor-crosshair"
                onMouseEnter={() => setHoverIdx(i)}
                onMouseLeave={() => setHoverIdx(null)}
              />
            ))}
            <text x={W / 2} y={H - 6} textAnchor="middle" className="text-[10px] fill-slate-500 font-mono">
              Epoch (1 – {history.length})
            </text>
          </svg>
        </div>
      </div>

      {/* Accuracy & Rare Attack Recall Curve */}
      <div className="space-y-2">
        <div className="flex items-center justify-between text-xs">
          <span className="font-medium text-slate-900">Validation F1 & Attack Recall (%)</span>
          <span className="font-mono text-slate-500">Green: Recall · Cobalt: F1 · Slate: Acc</span>
        </div>
        <div className="border border-slate-200 rounded-lg bg-slate-50/40 relative">
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto block">
            {[0, 0.25, 0.5, 0.75, 1].map((t) => {
              const y = padT + t * (H - padT - padB);
              const val = Math.round(100 * (1 - t));
              return (
                <g key={t}>
                  <line x1={padL} x2={W - padR} y1={y} y2={y} stroke="#E2E8F0" />
                  <text x={padL - 6} y={y + 3} textAnchor="end" className="text-[10px] fill-slate-500 font-mono">
                    {val}%
                  </text>
                </g>
              );
            })}
            <path
              d={buildPath(history.map((e, i) => [xPos(i), yPct(e.valAccuracy)]))}
              fill="none"
              stroke="#64748B"
              strokeWidth="1.75"
              strokeDasharray="4 3"
            />
            <path
              d={buildPath(history.map((e, i) => [xPos(i), yPct(e.valF1)]))}
              fill="none"
              stroke="#1D4ED8"
              strokeWidth="2"
            />
            <path
              d={buildPath(history.map((e, i) => [xPos(i), yPct(e.valAttackRecall)]))}
              fill="none"
              stroke="#16A34A"
              strokeWidth="2"
            />
            {hoverIdx !== null && (
              <line
                x1={xPos(hoverIdx)}
                x2={xPos(hoverIdx)}
                y1={padT}
                y2={H - padB}
                stroke="#94A3B8"
                strokeDasharray="2 2"
              />
            )}
            {history.map((e, i) => (
              <rect
                key={e.epoch}
                x={xPos(i) - 12}
                y={padT}
                width={24}
                height={H - padT - padB}
                fill="transparent"
                className="cursor-crosshair"
                onMouseEnter={() => setHoverIdx(i)}
                onMouseLeave={() => setHoverIdx(null)}
              />
            ))}
            <text x={W / 2} y={H - 6} textAnchor="middle" className="text-[10px] fill-slate-500 font-mono">
              Epoch (1 – {history.length})
            </text>
          </svg>
        </div>
      </div>

      {hovered && (
        <div className="xl:col-span-2 px-4 py-2.5 bg-slate-50 border border-slate-200 rounded-lg flex flex-wrap items-center justify-between gap-4 text-xs font-mono tabular-nums text-slate-700">
          <span>Epoch {hovered.epoch}</span>
          <span>Train Loss: {hovered.trainLoss.toFixed(4)}</span>
          <span>Val Loss: {hovered.valLoss.toFixed(4)}</span>
          <span>Val Acc: {hovered.valAccuracy.toFixed(1)}%</span>
          <span>Val F1: {hovered.valF1.toFixed(1)}%</span>
          <span className="text-emerald-700 font-medium">
            Attack Recall: {hovered.valAttackRecall.toFixed(1)}%
          </span>
        </div>
      )}
    </div>
  );
}

export default function PipelineView({
  stage,
  onStageChange,
  session,
  loadingStage,
  onRunPreprocess,
  onRunSmoteEnn,
  onRunTrain,
  onGoToDataset,
  onGoToPredict,
  onGoToEvaluation,
}: PipelineViewProps) {
  const [prepConfig, setPrepConfig] = useState<PreprocessConfig>({
    scaler: 'standard',
    missingStrategy: 'median',
    encoding: 'frequency',
    dropDuplicates: true,
    dropIdentifiers: true,
  });

  const [smoteConfig, setSmoteConfig] = useState<SmoteEnnConfig>({
    kNeighbors: 5,
    targetRatio: 1.0,
    ennNeighbors: 3,
    enableEnn: true,
    ennMode: 'all',
    testSplitRatio: 0.25,
  });

  const [trainConfig, setTrainConfig] = useState<TrainConfig>({
    windowSize: 6,
    hiddenUnits: 12,
    epochs: 16,
    learningRate: 0.012,
    batchSize: 24,
    validationSplit: 0.2,
    focalGamma: 2.0,
    focalAlpha: 0.75,
  });

  if (!session.dataset) {
    return (
      <div className="bg-white border border-slate-200 rounded-xl p-12 text-center space-y-4">
        <h2 className="text-xl font-semibold text-slate-900">Dataset required to run pipeline</h2>
        <p className="text-sm text-slate-600 max-w-md mx-auto">
          Upload a network traffic CSV or select one of the benchmark datasets before running
          preprocessing, SMOTE-ENN balancing, and BiLSTM training.
        </p>
        <button
          type="button"
          onClick={onGoToDataset}
          className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors cursor-pointer"
        >
          Go to Dataset Upload
        </button>
      </div>
    );
  }

  const dataset: DatasetSummary = session.dataset;

  return (
    <div className="space-y-6">
      {/* Workspace Pipeline Stage Bar (below top bar) */}
      <div className="bg-white border border-slate-200 rounded-xl p-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1">
          {(
            [
              { id: 'preprocess', label: '01. Data Preprocessing', done: Boolean(session.preprocess) },
              { id: 'smote', label: '02. SMOTE-ENN Balancing', done: Boolean(session.smoteEnn) },
              { id: 'train', label: '03. BiLSTM + Attention Training', done: Boolean(session.training) },
            ] as const
          ).map((item) => {
            const active = stage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onStageChange(item.id)}
                className={`inline-flex items-center gap-2 px-4 py-2 text-xs font-medium rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  active
                    ? 'bg-slate-900 text-white'
                    : 'text-slate-600 hover:text-slate-900 hover:bg-slate-100'
                }`}
              >
                {item.done && (
                  <Check className={`w-3.5 h-3.5 ${active ? 'text-emerald-400' : 'text-emerald-600'}`} />
                )}
                {item.label}
              </button>
            );
          })}
        </div>

        <div className="px-3 text-xs font-mono text-slate-500">
          Active Dataset: {dataset.name} ({dataset.rowCount} rows)
        </div>
      </div>

      {/* STAGE 1: PREPROCESSING */}
      {stage === 'preprocess' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          <aside className="lg:col-span-4 bg-white border border-slate-200 rounded-xl p-6 space-y-5">
            <div>
              <h2 className="text-base font-semibold text-slate-900">Preprocessing Parameters</h2>
              <p className="text-xs text-slate-500 mt-1">
                Clean invalid values, encode categorical protocols/services, and scale features.
              </p>
            </div>

            <div className="space-y-4 text-sm">
              <div>
                <label className="block text-xs font-medium text-slate-700 mb-1.5">
                  Feature Normalization
                </label>
                <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-lg">
                  {(['standard', 'minmax'] as const).map((sc) => (
                    <button
                      key={sc}
                      type="button"
                      onClick={() => setPrepConfig((p) => ({ ...p, scaler: sc }))}
                      className={`py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
                        prepConfig.scaler === sc
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {sc === 'standard' ? 'StandardScaler' : 'MinMaxScaler'}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-700 mb-1.5">
                  Missing & Infinity Values
                </label>
                <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-lg">
                  {(['median', 'drop'] as const).map((ms) => (
                    <button
                      key={ms}
                      type="button"
                      onClick={() => setPrepConfig((p) => ({ ...p, missingStrategy: ms }))}
                      className={`py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
                        prepConfig.missingStrategy === ms
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {ms === 'median' ? 'Median Impute' : 'Drop Rows'}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-700 mb-1.5">
                  Categorical Encoding
                </label>
                <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-lg">
                  {(['frequency', 'onehot'] as const).map((enc) => (
                    <button
                      key={enc}
                      type="button"
                      onClick={() => setPrepConfig((p) => ({ ...p, encoding: enc }))}
                      className={`py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
                        prepConfig.encoding === enc
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {enc === 'frequency' ? 'Frequency' : 'One-Hot'}
                    </button>
                  ))}
                </div>
              </div>

              <label className="flex items-center justify-between pt-2 border-t border-slate-100 cursor-pointer">
                <span className="text-xs font-medium text-slate-700">Remove Duplicate Flows</span>
                <input
                  type="checkbox"
                  checked={prepConfig.dropDuplicates}
                  onChange={(e) =>
                    setPrepConfig((p) => ({ ...p, dropDuplicates: e.target.checked }))
                  }
                  className="w-4 h-4 accent-blue-700"
                />
              </label>

              <label className="flex items-center justify-between cursor-pointer">
                <span className="text-xs font-medium text-slate-700">Drop ID / Timestamp Columns</span>
                <input
                  type="checkbox"
                  checked={prepConfig.dropIdentifiers}
                  onChange={(e) =>
                    setPrepConfig((p) => ({ ...p, dropIdentifiers: e.target.checked }))
                  }
                  className="w-4 h-4 accent-blue-700"
                />
              </label>
            </div>

            <button
              type="button"
              disabled={loadingStage === 'preprocess'}
              onClick={() => void onRunPreprocess(prepConfig)}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors cursor-pointer disabled:opacity-50"
            >
              <Play className="w-4 h-4" />
              {loadingStage === 'preprocess' ? 'Processing...' : 'Run Data Preprocessing'}
            </button>
          </aside>

          <div className="lg:col-span-8 space-y-6">
            {!session.preprocess ? (
              <div className="bg-white border border-slate-200 rounded-xl p-10 text-center space-y-3">
                <h3 className="text-base font-semibold text-slate-900">
                  Ready to clean and normalize {dataset.rowCount} flows
                </h3>
                <p className="text-sm text-slate-500 max-w-md mx-auto">
                  Detected {dataset.missingCells} missing values, {dataset.infinityCells} infinity
                  entries, and {dataset.duplicateRows} duplicate rows. Run preprocessing to prepare
                  feature vectors for SMOTE-ENN.
                </p>
              </div>
            ) : (
              <>
                <div className="bg-white border border-slate-200 rounded-xl p-6 flex flex-wrap items-center justify-between gap-4">
                  <div>
                    <div className="text-xs font-mono text-emerald-700">Preprocessing Complete</div>
                    <h3 className="text-lg font-semibold text-slate-900 mt-0.5">
                      {session.preprocess.cleanedRows} clean vectors ·{' '}
                      {session.preprocess.featureNames.length} encoded features
                    </h3>
                  </div>
                  <button
                    type="button"
                    onClick={() => onStageChange('smote')}
                    className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-lg transition-colors cursor-pointer"
                  >
                    Next: SMOTE-ENN Balancing
                    <ArrowRight className="w-4 h-4" />
                  </button>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                  <div className="bg-white border border-slate-200 rounded-xl p-4">
                    <div className="text-xs text-slate-500">Cleaned Rows</div>
                    <div className="text-2xl font-mono font-semibold tabular-nums text-slate-900 mt-1">
                      {session.preprocess.cleanedRows}
                    </div>
                    <div className="text-xs font-mono text-slate-500 mt-1">
                      {session.preprocess.duplicatesRemoved} duplicates removed
                    </div>
                  </div>
                  <div className="bg-white border border-slate-200 rounded-xl p-4">
                    <div className="text-xs text-slate-500">Artifacts Fixed</div>
                    <div className="text-2xl font-mono font-semibold tabular-nums text-slate-900 mt-1">
                      {session.preprocess.missingImputed + session.preprocess.infinitiesFixed}
                    </div>
                    <div className="text-xs font-mono text-slate-500 mt-1">
                      {session.preprocess.missingImputed} NaN · {session.preprocess.infinitiesFixed} Inf
                    </div>
                  </div>
                  <div className="bg-white border border-slate-200 rounded-xl p-4">
                    <div className="text-xs text-slate-500">Encoded Categorical</div>
                    <div className="text-2xl font-mono font-semibold tabular-nums text-slate-900 mt-1">
                      {session.preprocess.encodedCategoricalColumns.length}
                    </div>
                    <div className="text-xs font-mono text-slate-500 mt-1 truncate">
                      {session.preprocess.encodedCategoricalColumns.join(', ') || 'None'}
                    </div>
                  </div>
                  <div className="bg-white border border-slate-200 rounded-xl p-4">
                    <div className="text-xs text-slate-500">Dropped Columns</div>
                    <div className="text-2xl font-mono font-semibold tabular-nums text-slate-900 mt-1">
                      {session.preprocess.droppedColumns.length}
                    </div>
                    <div className="text-xs font-mono text-slate-500 mt-1 truncate">
                      {session.preprocess.droppedColumns.join(', ') || 'None'}
                    </div>
                  </div>
                </div>

                {/* Before vs After Normalization Stats */}
                <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
                  <div className="px-6 py-4 border-b border-slate-200 flex items-center justify-between">
                    <h3 className="text-base font-semibold text-slate-900">
                      Before vs. After Scaling ({session.preprocess.scaler === 'standard' ? 'Z-Score' : 'MinMax [0, 1]'})
                    </h3>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                        <tr>
                          <th className="py-2.5 px-4 font-medium">Feature</th>
                          <th className="py-2.5 px-4 font-medium text-right">Raw Mean</th>
                          <th className="py-2.5 px-4 font-medium text-right">Raw Std</th>
                          <th className="py-2.5 px-4 font-medium text-right">Scaled Mean</th>
                          <th className="py-2.5 px-4 font-medium text-right">Scaled Std</th>
                          <th className="py-2.5 px-4 font-medium text-right">Scaled Range</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {session.preprocess.featureStats.map((st) => (
                          <tr key={st.feature} className="hover:bg-slate-50/70">
                            <td className="py-2 px-4 font-mono font-medium text-slate-800">
                              {st.feature}
                            </td>
                            <td className="py-2 px-4 text-right font-mono tabular-nums text-slate-600">
                              {st.rawMean.toFixed(2)}
                            </td>
                            <td className="py-2 px-4 text-right font-mono tabular-nums text-slate-600">
                              {st.rawStd.toFixed(2)}
                            </td>
                            <td className="py-2 px-4 text-right font-mono tabular-nums text-blue-700 font-medium">
                              {st.normMean.toFixed(3)}
                            </td>
                            <td className="py-2 px-4 text-right font-mono tabular-nums text-blue-700 font-medium">
                              {st.normStd.toFixed(3)}
                            </td>
                            <td className="py-2 px-4 text-right font-mono tabular-nums text-slate-600">
                              [{st.normMin.toFixed(2)}, {st.normMax.toFixed(2)}]
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </>
            )}
          </div>
        </div>
      )}

      {/* STAGE 2: SMOTE-ENN */}
      {stage === 'smote' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          <aside className="lg:col-span-4 bg-white border border-slate-200 rounded-xl p-6 space-y-5">
            <div>
              <h2 className="text-base font-semibold text-slate-900">SMOTE-ENN Configuration</h2>
              <p className="text-xs text-slate-500 mt-1">
                Oversample minority attack flows via k-NN interpolation, then clean overlapping border noise with Edited Nearest Neighbors.
              </p>
            </div>

            <div className="space-y-4 text-xs">
              <div>
                <div className="flex justify-between font-medium text-slate-700 mb-1">
                  <span>Held-Out Test Split</span>
                  <span className="font-mono tabular-nums">
                    {Math.round(smoteConfig.testSplitRatio * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0.15}
                  max={0.4}
                  step={0.05}
                  value={smoteConfig.testSplitRatio}
                  onChange={(e) =>
                    setSmoteConfig((p) => ({ ...p, testSplitRatio: Number(e.target.value) }))
                  }
                  className="w-full accent-blue-700"
                />
              </div>

              <div>
                <div className="flex justify-between font-medium text-slate-700 mb-1">
                  <span>SMOTE k-Neighbors</span>
                  <span className="font-mono tabular-nums">k = {smoteConfig.kNeighbors}</span>
                </div>
                <input
                  type="range"
                  min={2}
                  max={9}
                  step={1}
                  value={smoteConfig.kNeighbors}
                  onChange={(e) =>
                    setSmoteConfig((p) => ({ ...p, kNeighbors: Number(e.target.value) }))
                  }
                  className="w-full accent-blue-700"
                />
              </div>

              <div>
                <div className="flex justify-between font-medium text-slate-700 mb-1">
                  <span>Target Minority Balance Ratio</span>
                  <span className="font-mono tabular-nums">
                    {Math.round(smoteConfig.targetRatio * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0.4}
                  max={1.0}
                  step={0.1}
                  value={smoteConfig.targetRatio}
                  onChange={(e) =>
                    setSmoteConfig((p) => ({ ...p, targetRatio: Number(e.target.value) }))
                  }
                  className="w-full accent-blue-700"
                />
              </div>

              <label className="flex items-center justify-between pt-2 border-t border-slate-100 cursor-pointer">
                <span className="font-medium text-slate-700">Enable ENN Border Cleaning</span>
                <input
                  type="checkbox"
                  checked={smoteConfig.enableEnn}
                  onChange={(e) =>
                    setSmoteConfig((p) => ({ ...p, enableEnn: e.target.checked }))
                  }
                  className="w-4 h-4 accent-blue-700"
                />
              </label>

              {smoteConfig.enableEnn && (
                <>
                  <div>
                    <div className="flex justify-between font-medium text-slate-700 mb-1">
                      <span>ENN Neighbors</span>
                      <span className="font-mono tabular-nums">{smoteConfig.ennNeighbors}-NN</span>
                    </div>
                    <input
                      type="range"
                      min={3}
                      max={7}
                      step={2}
                      value={smoteConfig.ennNeighbors}
                      onChange={(e) =>
                        setSmoteConfig((p) => ({ ...p, ennNeighbors: Number(e.target.value) }))
                      }
                      className="w-full accent-blue-700"
                    />
                  </div>

                  <div>
                    <label className="block font-medium text-slate-700 mb-1.5">ENN Scope</label>
                    <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-lg">
                      {(['all', 'majority'] as const).map((mode) => (
                        <button
                          key={mode}
                          type="button"
                          onClick={() => setSmoteConfig((p) => ({ ...p, ennMode: mode }))}
                          className={`py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
                            smoteConfig.ennMode === mode
                              ? 'bg-white text-slate-900 shadow-xs'
                              : 'text-slate-600 hover:text-slate-900'
                          }`}
                        >
                          {mode === 'all' ? 'All Classes' : 'Majority Only'}
                        </button>
                      ))}
                    </div>
                  </div>
                </>
              )}
            </div>

            <button
              type="button"
              disabled={!session.preprocess || loadingStage === 'smote'}
              onClick={() => void onRunSmoteEnn(smoteConfig)}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors cursor-pointer disabled:opacity-50"
            >
              <Play className="w-4 h-4" />
              {loadingStage === 'smote' ? 'Synthesizing & Cleaning...' : 'Apply SMOTE-ENN'}
            </button>
          </aside>

          <div className="lg:col-span-8 space-y-6">
            {!session.preprocess ? (
              <div className="bg-white border border-slate-200 rounded-xl p-10 text-center space-y-3">
                <h3 className="text-base font-semibold text-slate-900">
                  Run Data Preprocessing first
                </h3>
                <p className="text-sm text-slate-500">
                  SMOTE-ENN interpolates in standardized feature space and requires preprocessed vectors.
                </p>
                <button
                  type="button"
                  onClick={() => onStageChange('preprocess')}
                  className="px-4 py-2 text-sm font-medium text-white bg-slate-900 rounded-lg cursor-pointer"
                >
                  Open Data Preprocessing
                </button>
              </div>
            ) : !session.smoteEnn ? (
              <div className="bg-white border border-slate-200 rounded-xl p-10 text-center space-y-2">
                <h3 className="text-base font-semibold text-slate-900">
                  Ready to balance {session.preprocess.cleanedRows} preprocessed flows
                </h3>
                <p className="text-sm text-slate-500 max-w-lg mx-auto">
                  Training split currently has {session.preprocess.normalCount} Normal vs{' '}
                  {session.preprocess.attackCount} Attack records overall. Click Apply SMOTE-ENN to
                  synthesize minority attacks on the training split while keeping the test split
                  untouched.
                </p>
              </div>
            ) : (
              <>
                <div className="bg-white border border-slate-200 rounded-xl p-6 flex flex-wrap items-center justify-between gap-4">
                  <div>
                    <div className="text-xs font-mono text-emerald-700">
                      SMOTE-ENN Applied to Training Split Only (Zero Test Leakage)
                    </div>
                    <h3 className="text-lg font-semibold text-slate-900 mt-0.5">
                      Imbalance reduced from {session.smoteEnn.imbalanceBefore}:1 to{' '}
                      {session.smoteEnn.imbalanceAfter}:1
                    </h3>
                  </div>
                  <button
                    type="button"
                    onClick={() => onStageChange('train')}
                    className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-lg transition-colors cursor-pointer"
                  >
                    Next: Sequence & BiLSTM Training
                    <ArrowRight className="w-4 h-4" />
                  </button>
                </div>

                {/* Before vs After Class Count Cards */}
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                  <div className="bg-white border border-slate-200 rounded-xl p-4">
                    <div className="text-xs text-slate-500">Train Before</div>
                    <div className="text-xl font-mono font-semibold tabular-nums text-slate-900 mt-1">
                      {session.smoteEnn.trainBeforeNormal} / {session.smoteEnn.trainBeforeAttack}
                    </div>
                    <div className="text-xs font-mono text-slate-500 mt-1">Normal / Attack</div>
                  </div>
                  <div className="bg-white border border-slate-200 rounded-xl p-4">
                    <div className="text-xs text-slate-500">SMOTE Synthesized</div>
                    <div className="text-xl font-mono font-semibold tabular-nums text-blue-700 mt-1">
                      +{session.smoteEnn.smoteGenerated}
                    </div>
                    <div className="text-xs font-mono text-slate-500 mt-1">Minority samples</div>
                  </div>
                  <div className="bg-white border border-slate-200 rounded-xl p-4">
                    <div className="text-xs text-slate-500">ENN Noise Removed</div>
                    <div className="text-xl font-mono font-semibold tabular-nums text-amber-700 mt-1">
                      -{session.smoteEnn.ennRemovedNormal + session.smoteEnn.ennRemovedAttack}
                    </div>
                    <div className="text-xs font-mono text-slate-500 mt-1">
                      {session.smoteEnn.ennRemovedNormal} Norm · {session.smoteEnn.ennRemovedAttack} Atk
                    </div>
                  </div>
                  <div className="bg-white border border-slate-200 rounded-xl p-4">
                    <div className="text-xs text-slate-500">Train After SMOTE-ENN</div>
                    <div className="text-xl font-mono font-semibold tabular-nums text-emerald-700 mt-1">
                      {session.smoteEnn.trainAfterNormal} / {session.smoteEnn.trainAfterAttack}
                    </div>
                    <div className="text-xs font-mono text-slate-500 mt-1">
                      Held-out test: {session.smoteEnn.testNormal}/{session.smoteEnn.testAttack}
                    </div>
                  </div>
                </div>

                {/* Before vs After Bar Visual */}
                <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
                  <h3 className="text-base font-semibold text-slate-900">
                    Training Split Class Distribution Shift
                  </h3>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-6">
                    <div className="space-y-2">
                      <div className="text-xs font-medium text-slate-600">
                        Before SMOTE-ENN ({session.smoteEnn.imbalanceBefore}:1)
                      </div>
                      <div className="space-y-2">
                        <div>
                          <div className="flex justify-between text-xs font-mono tabular-nums mb-1">
                            <span>Normal</span>
                            <span>{session.smoteEnn.trainBeforeNormal}</span>
                          </div>
                          <div className="h-3 bg-slate-100 rounded-full overflow-hidden">
                            <div className="h-full bg-slate-500 rounded-full w-full" />
                          </div>
                        </div>
                        <div>
                          <div className="flex justify-between text-xs font-mono tabular-nums mb-1">
                            <span>Attack</span>
                            <span>{session.smoteEnn.trainBeforeAttack}</span>
                          </div>
                          <div className="h-3 bg-slate-100 rounded-full overflow-hidden">
                            <div
                              className="h-full bg-rose-600 rounded-full"
                              style={{
                                width: `${Math.min(
                                  100,
                                  (session.smoteEnn.trainBeforeAttack /
                                    Math.max(1, session.smoteEnn.trainBeforeNormal)) *
                                    100
                                )}%`,
                              }}
                            />
                          </div>
                        </div>
                      </div>
                    </div>

                    <div className="space-y-2">
                      <div className="text-xs font-medium text-slate-600">
                        After SMOTE-ENN ({session.smoteEnn.imbalanceAfter}:1)
                      </div>
                      <div className="space-y-2">
                        <div>
                          <div className="flex justify-between text-xs font-mono tabular-nums mb-1">
                            <span>Normal (Cleaned)</span>
                            <span>{session.smoteEnn.trainAfterNormal}</span>
                          </div>
                          <div className="h-3 bg-slate-100 rounded-full overflow-hidden">
                            <div
                              className="h-full bg-slate-500 rounded-full"
                              style={{
                                width: `${Math.min(
                                  100,
                                  (session.smoteEnn.trainAfterNormal /
                                    Math.max(
                                      1,
                                      Math.max(
                                        session.smoteEnn.trainAfterNormal,
                                        session.smoteEnn.trainAfterAttack
                                      )
                                    )) *
                                    100
                                )}%`,
                              }}
                            />
                          </div>
                        </div>
                        <div>
                          <div className="flex justify-between text-xs font-mono tabular-nums mb-1">
                            <span>Attack (Original + SMOTE)</span>
                            <span>{session.smoteEnn.trainAfterAttack}</span>
                          </div>
                          <div className="h-3 bg-slate-100 rounded-full overflow-hidden">
                            <div
                              className="h-full bg-blue-700 rounded-full"
                              style={{
                                width: `${Math.min(
                                  100,
                                  (session.smoteEnn.trainAfterAttack /
                                    Math.max(
                                      1,
                                      Math.max(
                                        session.smoteEnn.trainAfterNormal,
                                        session.smoteEnn.trainAfterAttack
                                      )
                                    )) *
                                    100
                                )}%`,
                              }}
                            />
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>

                {/* 2D PCA Projection Scatter */}
                <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
                  <div>
                    <h3 className="text-base font-semibold text-slate-900">
                      2D PCA Feature Space Projection
                    </h3>
                    <p className="text-xs text-slate-500 mt-0.5">
                      Inspect synthetic SMOTE minority clusters and borderline noise points removed by ENN.
                    </p>
                  </div>
                  <PcaScatterChart
                    points={session.smoteEnn.projectionPoints}
                    variance={session.smoteEnn.pcaExplainedVariance}
                  />
                </div>
              </>
            )}
          </div>
        </div>
      )}

      {/* STAGE 3: SEQUENCE BUILDING & BILSTM + ATTENTION TRAINING */}
      {stage === 'train' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          <aside className="lg:col-span-4 bg-white border border-slate-200 rounded-xl p-6 space-y-5">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Sequence & BiLSTM Hyperparameters
              </h2>
              <p className="text-xs text-slate-500 mt-1">
                Construct temporal traffic windows [T, F] and train Bidirectional LSTM with Additive Attention using Focal Loss.
              </p>
            </div>

            <div className="space-y-4 text-xs">
              <div>
                <div className="flex justify-between font-medium text-slate-700 mb-1">
                  <span>Sequence Window Length (T)</span>
                  <span className="font-mono tabular-nums">{trainConfig.windowSize} steps</span>
                </div>
                <input
                  type="range"
                  min={4}
                  max={10}
                  step={1}
                  value={trainConfig.windowSize}
                  onChange={(e) =>
                    setTrainConfig((p) => ({ ...p, windowSize: Number(e.target.value) }))
                  }
                  className="w-full accent-blue-700"
                />
              </div>

              <div>
                <div className="flex justify-between font-medium text-slate-700 mb-1">
                  <span>BiLSTM Hidden Units (per dir)</span>
                  <span className="font-mono tabular-nums">
                    {trainConfig.hiddenUnits} ({trainConfig.hiddenUnits * 2} bi)
                  </span>
                </div>
                <input
                  type="range"
                  min={8}
                  max={20}
                  step={2}
                  value={trainConfig.hiddenUnits}
                  onChange={(e) =>
                    setTrainConfig((p) => ({ ...p, hiddenUnits: Number(e.target.value) }))
                  }
                  className="w-full accent-blue-700"
                />
              </div>

              <div>
                <div className="flex justify-between font-medium text-slate-700 mb-1">
                  <span>Training Epochs</span>
                  <span className="font-mono tabular-nums">{trainConfig.epochs}</span>
                </div>
                <input
                  type="range"
                  min={8}
                  max={30}
                  step={2}
                  value={trainConfig.epochs}
                  onChange={(e) =>
                    setTrainConfig((p) => ({ ...p, epochs: Number(e.target.value) }))
                  }
                  className="w-full accent-blue-700"
                />
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Learning Rate</label>
                  <select
                    value={trainConfig.learningRate}
                    onChange={(e) =>
                      setTrainConfig((p) => ({ ...p, learningRate: Number(e.target.value) }))
                    }
                    className="w-full border border-slate-200 rounded-lg px-2.5 py-1.5 font-mono text-xs bg-white"
                  >
                    <option value={0.005}>0.005</option>
                    <option value={0.008}>0.008</option>
                    <option value={0.012}>0.012</option>
                    <option value={0.02}>0.020</option>
                  </select>
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Batch Size</label>
                  <select
                    value={trainConfig.batchSize}
                    onChange={(e) =>
                      setTrainConfig((p) => ({ ...p, batchSize: Number(e.target.value) }))
                    }
                    className="w-full border border-slate-200 rounded-lg px-2.5 py-1.5 font-mono text-xs bg-white"
                  >
                    <option value={8}>8</option>
                    <option value={12}>12</option>
                    <option value={16}>16</option>
                    <option value={24}>24</option>
                    <option value={32}>32</option>
                    <option value={48}>48</option>
                    <option value={64}>64</option>
                  </select>
                </div>
              </div>

              <div>
                <div className="flex justify-between font-medium text-slate-700 mb-1">
                  <span>Validation Split</span>
                  <span className="font-mono tabular-nums">
                    {Math.round(trainConfig.validationSplit * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0.1}
                  max={0.35}
                  step={0.05}
                  value={trainConfig.validationSplit}
                  onChange={(e) =>
                    setTrainConfig((p) => ({ ...p, validationSplit: Number(e.target.value) }))
                  }
                  className="w-full accent-blue-700"
                />
              </div>

              <div className="pt-2 border-t border-slate-100 space-y-3">
                <div className="font-medium text-slate-800">Focal Loss Objective</div>
                <div>
                  <div className="flex justify-between font-medium text-slate-700 mb-1">
                    <span>Focusing Gamma (γ)</span>
                    <span className="font-mono tabular-nums">{trainConfig.focalGamma.toFixed(1)}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={4}
                    step={0.5}
                    value={trainConfig.focalGamma}
                    onChange={(e) =>
                      setTrainConfig((p) => ({ ...p, focalGamma: Number(e.target.value) }))
                    }
                    className="w-full accent-blue-700"
                  />
                </div>
                <div>
                  <div className="flex justify-between font-medium text-slate-700 mb-1">
                    <span>Attack Weight Alpha (α)</span>
                    <span className="font-mono tabular-nums">{trainConfig.focalAlpha.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.25}
                    max={0.9}
                    step={0.05}
                    value={trainConfig.focalAlpha}
                    onChange={(e) =>
                      setTrainConfig((p) => ({ ...p, focalAlpha: Number(e.target.value) }))
                    }
                    className="w-full accent-blue-700"
                  />
                </div>
              </div>
            </div>

            <button
              type="button"
              disabled={!session.smoteEnn || loadingStage === 'train'}
              onClick={() => void onRunTrain(trainConfig)}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors cursor-pointer disabled:opacity-50"
            >
              <Play className="w-4 h-4" />
              {loadingStage === 'train' ? 'Training BiLSTM + Attention...' : 'Train Model'}
            </button>
          </aside>

          <div className="lg:col-span-8 space-y-6">
            {!session.smoteEnn ? (
              <div className="bg-white border border-slate-200 rounded-xl p-10 text-center space-y-3">
                <h3 className="text-base font-semibold text-slate-900">
                  Run SMOTE-ENN Balancing first
                </h3>
                <p className="text-sm text-slate-500">
                  Sequence building constructs temporal windows from the balanced training split and untouched test split.
                </p>
                <button
                  type="button"
                  onClick={() => onStageChange('smote')}
                  className="px-4 py-2 text-sm font-medium text-white bg-slate-900 rounded-lg cursor-pointer"
                >
                  Open SMOTE-ENN Balancing
                </button>
              </div>
            ) : !session.training ? (
              <div className="bg-white border border-slate-200 rounded-xl p-10 text-center space-y-2">
                <h3 className="text-base font-semibold text-slate-900">
                  Balanced sequence tensors ready for training
                </h3>
                <p className="text-sm text-slate-500 max-w-lg mx-auto">
                  Training will build {trainConfig.windowSize}-step sequences from{' '}
                  {session.smoteEnn.trainAfterNormal + session.smoteEnn.trainAfterAttack} balanced
                  flows and optimize the BiLSTM + Additive Attention network with Focal Loss.
                </p>
              </div>
            ) : (
              <>
                {/* Training Completion Header */}
                <div className="bg-white border border-slate-200 rounded-xl p-6 flex flex-wrap items-center justify-between gap-4">
                  <div>
                    <div className="text-xs font-mono text-emerald-700">
                      Model Converged · {session.training.trainingDurationMs} ms ·{' '}
                      {session.training.parameterCount.toLocaleString()} parameters
                    </div>
                    <h3 className="text-lg font-semibold text-slate-900 mt-0.5">
                      {session.training.architecture}
                    </h3>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={onGoToPredict}
                      className="px-3.5 py-2 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 rounded-lg transition-colors cursor-pointer whitespace-nowrap"
                    >
                      Predict Traffic
                    </button>
                    <button
                      type="button"
                      onClick={onGoToEvaluation}
                      className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-lg transition-colors cursor-pointer whitespace-nowrap"
                    >
                      Evaluation Dashboard
                      <ArrowRight className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>

                {/* Sequence Tensor Specification */}
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                  <div className="bg-white border border-slate-200 rounded-xl p-4">
                    <div className="text-xs text-slate-500">Train Tensor Shape</div>
                    <div className="text-lg font-mono font-semibold tabular-nums text-slate-900 mt-1">
                      [{session.training.sequenceTrainShape.join(', ')}]
                    </div>
                    <div className="text-xs font-mono text-slate-500 mt-1">
                      Batch {session.training.config.batchSize} · Val [{session.training.sequenceValShape.join(', ')}]
                    </div>
                  </div>
                  <div className="bg-white border border-slate-200 rounded-xl p-4">
                    <div className="text-xs text-slate-500">Test Tensor Shape</div>
                    <div className="text-lg font-mono font-semibold tabular-nums text-slate-900 mt-1">
                      [{session.training.sequenceTestShape.join(', ')}]
                    </div>
                    <div className="text-xs font-mono text-slate-500 mt-1">
                      Val Split {Math.round(session.training.config.validationSplit * 100)}% · Held-out test
                    </div>
                  </div>
                  <div className="bg-white border border-slate-200 rounded-xl p-4">
                    <div className="text-xs text-slate-500">Test F1-Score</div>
                    <div className="text-2xl font-mono font-semibold tabular-nums text-blue-700 mt-1">
                      {session.training.metrics.f1Score.toFixed(2)}%
                    </div>
                    <div className="text-xs font-mono text-slate-500 mt-1">
                      Baseline: {session.training.baselineMetrics.f1Score.toFixed(2)}%
                    </div>
                  </div>
                  <div className="bg-white border border-slate-200 rounded-xl p-4">
                    <div className="text-xs text-slate-500">Attack Recall</div>
                    <div className="text-2xl font-mono font-semibold tabular-nums text-emerald-700 mt-1">
                      {session.training.metrics.recall.toFixed(2)}%
                    </div>
                    <div className="text-xs font-mono text-slate-500 mt-1">
                      FPR: {session.training.metrics.falsePositiveRate.toFixed(2)}%
                    </div>
                  </div>
                </div>

                {/* Epoch Training Curves */}
                <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
                  <h3 className="text-base font-semibold text-slate-900">
                    Epoch-by-Epoch Training & Validation Telemetry
                  </h3>
                  <TrainingCurvesChart history={session.training.epochHistory} />
                </div>

                {/* Attention Profile & Feature Importance */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
                    <div>
                      <h3 className="text-base font-semibold text-slate-900">
                        Temporal Attention Weight Profile
                      </h3>
                      <p className="text-xs text-slate-500 mt-0.5">
                        Mean Bahdanau attention weights across sequence timesteps t₁ … t_T.
                      </p>
                    </div>
                    <div className="space-y-2.5">
                      {session.training.meanAttentionByTimestep.attack.map((atkW, tIdx) => {
                        const normW = session.training!.meanAttentionByTimestep.normal[tIdx] ?? 0;
                        return (
                          <div key={tIdx} className="space-y-1">
                            <div className="flex justify-between text-xs font-mono tabular-nums text-slate-600">
                              <span>Timestep t{tIdx + 1}</span>
                              <span>
                                Attack {(atkW * 100).toFixed(1)}% · Normal {(normW * 100).toFixed(1)}%
                              </span>
                            </div>
                            <div className="grid grid-cols-2 gap-2">
                              <div className="h-2 bg-slate-100 rounded-full overflow-hidden">
                                <div
                                  className="h-full bg-rose-600 rounded-full"
                                  style={{ width: `${Math.min(100, atkW * 260)}%` }}
                                />
                              </div>
                              <div className="h-2 bg-slate-100 rounded-full overflow-hidden">
                                <div
                                  className="h-full bg-slate-500 rounded-full"
                                  style={{ width: `${Math.min(100, normW * 260)}%` }}
                                />
                              </div>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
                    <div>
                      <h3 className="text-base font-semibold text-slate-900">
                        Top Learned Feature Salience
                      </h3>
                      <p className="text-xs text-slate-500 mt-0.5">
                        Relative L1 input-gate magnitude across forward and backward LSTM cells.
                      </p>
                    </div>
                    <div className="space-y-2">
                      {session.training.featureImportance.slice(0, 8).map((item) => (
                        <div key={item.feature} className="space-y-1">
                          <div className="flex justify-between text-xs">
                            <span className="font-mono text-slate-800 truncate max-w-[70%]">
                              {item.feature}
                            </span>
                            <span className="font-mono tabular-nums text-slate-600">
                              {item.importance.toFixed(1)}%
                            </span>
                          </div>
                          <div className="h-1.5 bg-slate-100 rounded-full overflow-hidden">
                            <div
                              className="h-full bg-blue-700 rounded-full"
                              style={{ width: `${item.importance}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

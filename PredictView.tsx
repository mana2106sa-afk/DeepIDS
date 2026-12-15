import { useEffect, useRef, useState } from 'react';
import { Play, Search, ShieldAlert, ShieldCheck, Upload } from 'lucide-react';
import type {
  BatchPredictionRow,
  ColumnProfile,
  PipelineSessionSnapshot,
  PredictionResult,
  RawFlowRecord,
} from '../types/deepids';

interface PredictViewProps {
  session: PipelineSessionSnapshot;
  onGoToTraining: () => void;
}

interface SampleFlowItem {
  title: string;
  groundTruth: 'NORMAL' | 'ATTACK';
  subtype: string;
  flow: RawFlowRecord;
}

export default function PredictView({ session, onGoToTraining }: PredictViewProps) {
  const [mode, setMode] = useState<'single' | 'batch'>('single');
  const [samples, setSamples] = useState<SampleFlowItem[]>([]);
  const [editableColumns, setEditableColumns] = useState<ColumnProfile[]>([]);
  const [selectedSampleTitle, setSelectedSampleTitle] = useState<string>('');
  const [flowValues, setFlowValues] = useState<RawFlowRecord>({});
  const [prediction, setPrediction] = useState<PredictionResult | null>(null);
  const [predicting, setPredicting] = useState(false);

  // Batch prediction state
  const [batchRows, setBatchRows] = useState<BatchPredictionRow[]>([]);
  const [batchLoading, setBatchLoading] = useState(false);
  const [batchFilter, setBatchFilter] = useState<'all' | 'NORMAL' | 'ATTACK'>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const batchFileRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!session.training) return;
    let active = true;
    fetch('/api/sample-flows')
      .then((r) => r.json())
      .then((data) => {
        if (!active) return;
        const list = (data.samples ?? []) as SampleFlowItem[];
        const cols = (data.editableColumns ?? []) as ColumnProfile[];
        setSamples(list);
        setEditableColumns(cols);
        if (list.length > 0) {
          setSelectedSampleTitle(list[0].title);
          setFlowValues({ ...list[0].flow });
        }
      })
      .catch(() => {
        // Silent fallback if not ready
      });
    return () => {
      active = false;
    };
  }, [session.training?.modelId]);

  if (!session.training) {
    return (
      <div className="bg-white border border-slate-200 rounded-xl p-12 text-center space-y-4">
        <h2 className="text-xl font-semibold text-slate-900">
          Trained BiLSTM + Attention model required
        </h2>
        <p className="text-sm text-slate-600 max-w-md mx-auto">
          Complete preprocessing, SMOTE-ENN balancing, and BiLSTM training before running single-flow
          or batch attack predictions.
        </p>
        <button
          type="button"
          onClick={onGoToTraining}
          className="px-4 py-2 text-sm font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-lg cursor-pointer"
        >
          Open Pipeline Training
        </button>
      </div>
    );
  }

  const handleSelectSample = (sample: SampleFlowItem) => {
    setSelectedSampleTitle(sample.title);
    setFlowValues({ ...sample.flow });
    setPrediction(null);
    setErrorMsg(null);
  };

  const handleSinglePredict = async () => {
    setPredicting(true);
    setErrorMsg(null);
    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ flow: flowValues }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Prediction failed.');
      setPrediction(data.prediction as PredictionResult);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Prediction failed.');
    } finally {
      setPredicting(false);
    }
  };

  const handleRunBatch = async (csvText?: string) => {
    setBatchLoading(true);
    setErrorMsg(null);
    try {
      const res = await fetch('/api/predict/batch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(csvText ? { csvText } : {}),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Batch inference failed.');
      setBatchRows((data.predictions ?? []) as BatchPredictionRow[]);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Batch inference failed.');
    } finally {
      setBatchLoading(false);
    }
  };

  const filteredBatch = batchRows.filter((r) => {
    if (batchFilter !== 'all' && r.label !== batchFilter) return false;
    if (searchQuery.trim() !== '') {
      const q = searchQuery.toLowerCase();
      const hay = `${r.label} ${r.actualLabel ?? ''} ${JSON.stringify(r.summary)}`.toLowerCase();
      return hay.includes(q);
    }
    return true;
  });

  const normalBatchCount = batchRows.filter((r) => r.label === 'NORMAL').length;
  const attackBatchCount = batchRows.filter((r) => r.label === 'ATTACK').length;

  return (
    <div className="space-y-6">
      {/* Mode Switch Toolbar */}
      <div className="bg-white border border-slate-200 rounded-xl p-2 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => setMode('single')}
            className={`px-4 py-2 text-xs font-medium rounded-lg transition-colors cursor-pointer ${
              mode === 'single'
                ? 'bg-slate-900 text-white'
                : 'text-slate-600 hover:text-slate-900 hover:bg-slate-100'
            }`}
          >
            Single Flow Inspector
          </button>
          <button
            type="button"
            onClick={() => setMode('batch')}
            className={`px-4 py-2 text-xs font-medium rounded-lg transition-colors cursor-pointer ${
              mode === 'batch'
                ? 'bg-slate-900 text-white'
                : 'text-slate-600 hover:text-slate-900 hover:bg-slate-100'
            }`}
          >
            Batch Flow Inference
          </button>
        </div>

        <div className="px-3 text-xs font-mono text-slate-500">
          Decision Threshold: {session.training.testPredictions[0] ? 'Calibrated' : '0.50'} · Model:{' '}
          {session.dataset?.name}
        </div>
      </div>

      {errorMsg && (
        <div className="bg-rose-50 border border-rose-200 text-rose-800 text-xs rounded-xl px-4 py-3">
          {errorMsg}
        </div>
      )}

      {mode === 'single' ? (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          {/* Left: Feature Editor */}
          <div className="lg:col-span-6 bg-white border border-slate-200 rounded-xl p-6 space-y-5">
            <div className="space-y-2">
              <h2 className="text-base font-semibold text-slate-900">
                Network Flow Vector Input
              </h2>
              <p className="text-xs text-slate-500">
                Load a real traffic signature from the dataset or modify individual telemetry
                attributes to test sensitivity.
              </p>
            </div>

            {samples.length > 0 && (
              <div className="space-y-2">
                <div className="text-xs font-medium text-slate-700">Quick-Load Traffic Signatures</div>
                <div className="flex flex-wrap gap-1.5">
                  {samples.map((s) => (
                    <button
                      key={s.title}
                      type="button"
                      onClick={() => handleSelectSample(s)}
                      className={`px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors cursor-pointer ${
                        selectedSampleTitle === s.title
                          ? 'border-blue-700 bg-blue-50 text-blue-800'
                          : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                      }`}
                    >
                      {s.subtype}
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-2 border-t border-slate-100">
              {editableColumns.map((col) => {
                const rawVal = flowValues[col.name];
                return (
                  <div key={col.name}>
                    <label className="block text-xs font-mono text-slate-600 mb-1 truncate">
                      {col.name}
                    </label>
                    {col.type === 'categorical' ? (
                      <input
                        type="text"
                        value={rawVal === null || rawVal === undefined ? '' : String(rawVal)}
                        onChange={(e) =>
                          setFlowValues((prev) => ({ ...prev, [col.name]: e.target.value }))
                        }
                        className="w-full border border-slate-200 rounded-lg px-3 py-1.5 text-xs font-mono text-slate-900 bg-white focus:outline-none focus:border-blue-600"
                      />
                    ) : (
                      <input
                        type="number"
                        step="any"
                        value={rawVal === null || rawVal === undefined ? '' : String(rawVal)}
                        onChange={(e) =>
                          setFlowValues((prev) => ({
                            ...prev,
                            [col.name]: e.target.value === '' ? 0 : Number(e.target.value),
                          }))
                        }
                        className="w-full border border-slate-200 rounded-lg px-3 py-1.5 text-xs font-mono tabular-nums text-slate-900 bg-white focus:outline-none focus:border-blue-600"
                      />
                    )}
                  </div>
                );
              })}
            </div>

            <button
              type="button"
              disabled={predicting}
              onClick={() => void handleSinglePredict()}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors cursor-pointer disabled:opacity-50"
            >
              <Play className="w-4 h-4" />
              {predicting ? 'Evaluating Flow...' : 'Predict Traffic Class'}
            </button>
          </div>

          {/* Right: Prediction Verdict & Attribution */}
          <div className="lg:col-span-6 space-y-6">
            {!prediction ? (
              <div className="bg-white border border-slate-200 rounded-xl p-10 text-center space-y-2">
                <h3 className="text-base font-semibold text-slate-900">
                  Awaiting Flow Prediction
                </h3>
                <p className="text-sm text-slate-500 max-w-sm mx-auto">
                  Select a traffic signature or edit telemetry values on the left, then click
                  Predict Traffic Class to inspect the BiLSTM + Attention verdict.
                </p>
              </div>
            ) : (
              <>
                <div
                  className={`rounded-xl border p-6 flex items-start justify-between gap-4 ${
                    prediction.label === 'ATTACK'
                      ? 'bg-rose-50/70 border-rose-200'
                      : 'bg-emerald-50/70 border-emerald-200'
                  }`}
                >
                  <div className="flex items-start gap-3">
                    {prediction.label === 'ATTACK' ? (
                      <ShieldAlert className="w-6 h-6 text-rose-700 shrink-0 mt-0.5" />
                    ) : (
                      <ShieldCheck className="w-6 h-6 text-emerald-700 shrink-0 mt-0.5" />
                    )}
                    <div>
                      <div className="text-xs font-mono text-slate-600">
                        Model Prediction Verdict
                      </div>
                      <div
                        className={`text-2xl font-display font-bold tracking-tight mt-0.5 ${
                          prediction.label === 'ATTACK' ? 'text-rose-800' : 'text-emerald-800'
                        }`}
                      >
                        {prediction.label}
                      </div>
                      <div className="text-xs font-mono tabular-nums text-slate-700 mt-1">
                        Confidence: {prediction.confidence.toFixed(2)}% · Inference:{' '}
                        {prediction.latencyMs} ms
                      </div>
                    </div>
                  </div>

                  <div className="text-right font-mono tabular-nums">
                    <div className="text-xs text-slate-500">Attack Prob</div>
                    <div className="text-xl font-semibold text-slate-900">
                      {(prediction.attackProbability * 100).toFixed(2)}%
                    </div>
                    <div className="text-xs text-slate-500">
                      Threshold {(prediction.decisionThreshold * 100).toFixed(0)}%
                    </div>
                  </div>
                </div>

                {/* Probability Split & Focal Margin */}
                <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-semibold text-slate-900">
                      Class Probability & Decision Margin
                    </h3>
                    <span className="text-xs font-mono tabular-nums text-slate-500">
                      Margin: {prediction.focalLossMargin.toFixed(4)}
                    </span>
                  </div>
                  <div className="space-y-2.5 text-xs font-mono tabular-nums">
                    <div>
                      <div className="flex justify-between mb-1">
                        <span className="text-emerald-800">NORMAL</span>
                        <span>{(prediction.normalProbability * 100).toFixed(2)}%</span>
                      </div>
                      <div className="h-2.5 bg-slate-100 rounded-full overflow-hidden">
                        <div
                          className="h-full bg-emerald-600 rounded-full"
                          style={{ width: `${prediction.normalProbability * 100}%` }}
                        />
                      </div>
                    </div>
                    <div>
                      <div className="flex justify-between mb-1">
                        <span className="text-rose-800">ATTACK</span>
                        <span>{(prediction.attackProbability * 100).toFixed(2)}%</span>
                      </div>
                      <div className="h-2.5 bg-slate-100 rounded-full overflow-hidden">
                        <div
                          className="h-full bg-rose-600 rounded-full"
                          style={{ width: `${prediction.attackProbability * 100}%` }}
                        />
                      </div>
                    </div>
                  </div>
                </div>

                {/* Feature Perturbation Attribution */}
                <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
                  <div className="px-6 py-4 border-b border-slate-200">
                    <h3 className="text-sm font-semibold text-slate-900">
                      Top Contributing Features (Perturbation Sensitivity)
                    </h3>
                  </div>
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                      <tr>
                        <th className="py-2 px-4 font-medium">Feature</th>
                        <th className="py-2 px-4 font-medium text-right">Scaled Value</th>
                        <th className="py-2 px-4 font-medium text-right">Attack Prob Shift</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {prediction.topFeatures.map((feat) => (
                        <tr key={feat.feature}>
                          <td className="py-2 px-4 font-mono text-slate-800">{feat.feature}</td>
                          <td className="py-2 px-4 text-right font-mono tabular-nums text-slate-600">
                            {feat.zScore.toFixed(3)}
                          </td>
                          <td
                            className={`py-2 px-4 text-right font-mono tabular-nums font-medium ${
                              feat.contribution >= 0 ? 'text-rose-700' : 'text-emerald-700'
                            }`}
                          >
                            {feat.contribution >= 0 ? '+' : ''}
                            {feat.contribution.toFixed(2)}%
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </div>
        </div>
      ) : (
        /* BATCH INFERENCE MODE */
        <div className="space-y-6">
          <div className="bg-white border border-slate-200 rounded-xl p-6 flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Batch Network Traffic Inference
              </h2>
              <p className="text-xs text-slate-500 mt-1">
                Evaluate 30 held-out test flows sequentially or upload a custom unseen CSV batch.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <input
                ref={batchFileRef}
                type="file"
                accept=".csv,text/csv"
                className="hidden"
                onChange={async (e) => {
                  const f = e.target.files?.[0];
                  if (f) {
                    const txt = await f.text();
                    void handleRunBatch(txt);
                  }
                  e.target.value = '';
                }}
              />
              <button
                type="button"
                disabled={batchLoading}
                onClick={() => batchFileRef.current?.click()}
                className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 rounded-lg cursor-pointer whitespace-nowrap"
              >
                <Upload className="w-3.5 h-3.5" />
                Upload Unseen CSV
              </button>
              <button
                type="button"
                disabled={batchLoading}
                onClick={() => void handleRunBatch()}
                className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-lg cursor-pointer whitespace-nowrap"
              >
                <Play className="w-3.5 h-3.5" />
                {batchLoading ? 'Running Inference...' : 'Run Held-Out Test Batch'}
              </button>
            </div>
          </div>

          {batchRows.length > 0 && (
            <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
              <div className="px-6 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
                  {(
                    [
                      { id: 'all', label: `All (${batchRows.length})` },
                      { id: 'NORMAL', label: `NORMAL (${normalBatchCount})` },
                      { id: 'ATTACK', label: `ATTACK (${attackBatchCount})` },
                    ] as const
                  ).map((f) => (
                    <button
                      key={f.id}
                      type="button"
                      onClick={() => setBatchFilter(f.id)}
                      className={`px-3 py-1 text-xs font-medium rounded-md transition-colors cursor-pointer ${
                        batchFilter === f.id
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {f.label}
                    </button>
                  ))}
                </div>

                <div className="relative">
                  <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                  <input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Filter flows..."
                    className="pl-8 pr-3 py-1.5 text-xs border border-slate-200 rounded-lg focus:outline-none focus:border-blue-600"
                  />
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                    <tr>
                      <th className="py-2.5 px-4 font-medium">#</th>
                      <th className="py-2.5 px-4 font-medium">Prediction</th>
                      <th className="py-2.5 px-4 font-medium text-right">Attack Prob</th>
                      <th className="py-2.5 px-4 font-medium text-right">Confidence</th>
                      <th className="py-2.5 px-4 font-medium">Ground Truth</th>
                      <th className="py-2.5 px-4 font-medium">Flow Telemetry Snapshot</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {filteredBatch.map((row) => (
                      <tr key={row.rowIndex} className="hover:bg-slate-50/70">
                        <td className="py-2.5 px-4 font-mono tabular-nums text-slate-500">
                          {row.rowIndex}
                        </td>
                        <td className="py-2.5 px-4 font-mono font-semibold">
                          <span
                            className={
                              row.label === 'ATTACK' ? 'text-rose-700' : 'text-emerald-700'
                            }
                          >
                            {row.label}
                          </span>
                        </td>
                        <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                          {(row.attackProbability * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                          {row.confidence.toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-4 font-mono text-slate-600">
                          {row.actualLabel ?? 'Unlabeled'}
                          {row.matched !== undefined && (
                            <span
                              className={`ml-2 ${
                                row.matched ? 'text-emerald-700' : 'text-rose-700'
                              }`}
                            >
                              {row.matched ? '✓' : '✕'}
                            </span>
                          )}
                        </td>
                        <td className="py-2.5 px-4 font-mono text-slate-500 truncate max-w-md">
                          {Object.entries(row.summary)
                            .map(([k, v]) => `${k}=${v}`)
                            .join(' · ')}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

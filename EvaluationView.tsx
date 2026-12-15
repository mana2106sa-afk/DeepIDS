import { useState } from 'react';
import { Download, FileText, Printer } from 'lucide-react';
import type { CurvePoint, PipelineSessionSnapshot } from '../types/deepids';
import { exportEvaluationPdfReport } from '../utils/pdfReport';

interface EvaluationViewProps {
  session: PipelineSessionSnapshot;
  onGoToTraining: () => void;
}

function CurvePlot({
  title,
  xLabel,
  yLabel,
  points,
  aucLabel,
  diagonal,
}: {
  title: string;
  xLabel: string;
  yLabel: string;
  points: CurvePoint[];
  aucLabel: string;
  diagonal?: boolean;
}) {
  const W = 440;
  const H = 220;
  const padL = 42;
  const padR = 16;
  const padT = 16;
  const padB = 34;

  const px = (x: number) => padL + x * (W - padL - padR);
  const py = (y: number) => H - padB - y * (H - padT - padB);

  const pathD = points
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${px(p.x).toFixed(1)} ${py(p.y).toFixed(1)}`)
    .join(' ');

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-3">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
        <span className="text-xs font-mono font-medium text-blue-700">{aucLabel}</span>
      </div>
      <div className="border border-slate-200 rounded-lg bg-slate-50/40">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto block">
          {[0, 0.25, 0.5, 0.75, 1].map((t) => (
            <g key={t}>
              <line
                x1={padL}
                x2={W - padR}
                y1={py(t)}
                y2={py(t)}
                stroke="#E2E8F0"
              />
              <text
                x={padL - 6}
                y={py(t) + 3}
                textAnchor="end"
                className="text-[10px] fill-slate-500 font-mono"
              >
                {t.toFixed(2)}
              </text>
            </g>
          ))}
          {diagonal && (
            <line
              x1={px(0)}
              y1={py(0)}
              x2={px(1)}
              y2={py(1)}
              stroke="#CBD5E1"
              strokeDasharray="4 4"
            />
          )}
          <path d={pathD} fill="none" stroke="#1D4ED8" strokeWidth="2.25" />
          <text x={W / 2} y={H - 6} textAnchor="middle" className="text-[10px] fill-slate-500 font-mono">
            {xLabel}
          </text>
          <text
            x={12}
            y={H / 2}
            textAnchor="middle"
            transform={`rotate(-90 12 ${H / 2})`}
            className="text-[10px] fill-slate-500 font-mono"
          >
            {yLabel}
          </text>
        </svg>
      </div>
    </div>
  );
}

export default function EvaluationView({ session, onGoToTraining }: EvaluationViewProps) {
  const [inspectFilter, setInspectFilter] = useState<'all' | 'ATTACK' | 'NORMAL' | 'errors'>('all');
  const [pdfExporting, setPdfExporting] = useState(false);

  if (!session.training || !session.dataset || !session.preprocess || !session.smoteEnn) {
    return (
      <div className="bg-white border border-slate-200 rounded-xl p-12 text-center space-y-4">
        <h2 className="text-xl font-semibold text-slate-900">
          Evaluation Dashboard awaiting trained model
        </h2>
        <p className="text-sm text-slate-600 max-w-md mx-auto">
          Train the BiLSTM + Attention model to inspect Accuracy, Precision, Recall, F1-Score,
          Confusion Matrix, and export the Final Report.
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

  const tr = session.training;
  const cm = tr.confusionMatrix;
  const totalTest = Math.max(1, cm.tn + cm.fp + cm.fn + cm.tp);

  const handleExportPdf = () => {
    setPdfExporting(true);
    try {
      exportEvaluationPdfReport(session);
    } finally {
      setPdfExporting(false);
    }
  };

  const exportMarkdownReport = () => {
    const md = [
      `# DeepIDS Final Evaluation Report`,
      ``,
      `- **Dataset**: ${session.dataset!.name} (${session.dataset!.rowCount} flows)`,
      `- **Architecture**: ${tr.architecture}`,
      `- **Train Tensor Shape**: [${tr.sequenceTrainShape.join(', ')}]`,
      `- **Test Tensor Shape**: [${tr.sequenceTestShape.join(', ')}]`,
      ``,
      `## 1. Data Preprocessing & SMOTE-ENN Summary`,
      `- Cleaned Rows: ${session.preprocess!.cleanedRows} (${session.preprocess!.duplicatesRemoved} duplicates removed, ${session.preprocess!.missingImputed} missing imputed, ${session.preprocess!.infinitiesFixed} infinities fixed)`,
      `- Scaling: ${session.preprocess!.scaler}`,
      `- Imbalance Before SMOTE-ENN: ${session.smoteEnn!.imbalanceBefore}:1`,
      `- SMOTE Synthetic Minority Samples Generated: +${session.smoteEnn!.smoteGenerated}`,
      `- ENN Border Noise Removed: -${session.smoteEnn!.ennRemovedNormal + session.smoteEnn!.ennRemovedAttack}`,
      `- Imbalance After SMOTE-ENN: ${session.smoteEnn!.imbalanceAfter}:1`,
      ``,
      `## 2. Evaluation Metrics (Held-Out Test Split)`,
      `| Metric | DeepIDS (BiLSTM + Attn + Focal Loss + SMOTE-ENN) | Baseline (Unbalanced Cross-Entropy) |`,
      `|---|---|---|`,
      `| Accuracy | ${tr.metrics.accuracy.toFixed(2)}% | ${tr.baselineMetrics.accuracy.toFixed(2)}% |`,
      `| Precision | ${tr.metrics.precision.toFixed(2)}% | ${tr.baselineMetrics.precision.toFixed(2)}% |`,
      `| Recall (Attack) | ${tr.metrics.recall.toFixed(2)}% | ${tr.baselineMetrics.recall.toFixed(2)}% |`,
      `| F1-Score | ${tr.metrics.f1Score.toFixed(2)}% | ${tr.baselineMetrics.f1Score.toFixed(2)}% |`,
      `| False Positive Rate | ${tr.metrics.falsePositiveRate.toFixed(2)}% | ${tr.baselineMetrics.falsePositiveRate.toFixed(2)}% |`,
      `| ROC-AUC | ${tr.metrics.rocAuc.toFixed(4)} | ${tr.baselineMetrics.rocAuc.toFixed(4)} |`,
      ``,
      `## 3. Confusion Matrix`,
      `- True Negative (NORMAL -> NORMAL): ${cm.tn}`,
      `- False Positive (NORMAL -> ATTACK): ${cm.fp}`,
      `- False Negative (ATTACK -> NORMAL): ${cm.fn}`,
      `- True Positive (ATTACK -> ATTACK): ${cm.tp}`,
      ``,
      `## 4. Conclusion`,
      `DeepIDS improved rare network attack recall while maintaining controlled false alarms across ${totalTest} held-out test sequences.`,
    ].join('\n');

    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `deepids_report_${session.dataset!.id}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const exportJsonMetrics = () => {
    const blob = new Blob([JSON.stringify(session, null, 2)], {
      type: 'application/json;charset=utf-8',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `deepids_metrics_${session.dataset!.id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const filteredPredictions = tr.testPredictions.filter((p) => {
    if (inspectFilter === 'errors') return !p.correct;
    if (inspectFilter === 'ATTACK') return p.actualLabel === 'ATTACK';
    if (inspectFilter === 'NORMAL') return p.actualLabel === 'NORMAL';
    return true;
  });

  return (
    <div className="space-y-8">
      {/* Report Header & Export Actions */}
      <div className="bg-white border border-slate-200 rounded-xl p-6 flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="text-xs font-mono text-slate-500">
            Dataset: {session.dataset.name} · Test Sequences: {totalTest} · Model: {tr.architecture}
          </div>
          <h1 className="text-2xl font-semibold text-slate-900 mt-1">
            Evaluation Dashboard & Final Report
          </h1>
        </div>

        <div className="flex flex-wrap items-center gap-2 no-print">
          <button
            type="button"
            onClick={() => window.print()}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 rounded-lg cursor-pointer whitespace-nowrap"
          >
            <Printer className="w-3.5 h-3.5" />
            Print
          </button>
          <button
            type="button"
            onClick={exportJsonMetrics}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 rounded-lg cursor-pointer whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            Export JSON
          </button>
          <button
            type="button"
            onClick={exportMarkdownReport}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 rounded-lg cursor-pointer whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            Export Markdown
          </button>
          <button
            type="button"
            disabled={pdfExporting}
            onClick={handleExportPdf}
            className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-lg cursor-pointer whitespace-nowrap disabled:opacity-50"
          >
            <FileText className="w-3.5 h-3.5" />
            {pdfExporting ? 'Generating PDF...' : 'Export PDF Report'}
          </button>
        </div>
      </div>

      {/* 4 Core KPI Metrics */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <div className="text-xs text-slate-500">Accuracy</div>
          <div className="text-3xl font-mono font-semibold tabular-nums text-slate-900 mt-1">
            {tr.metrics.accuracy.toFixed(2)}%
          </div>
          <div className="text-xs font-mono text-slate-500 mt-1">
            ROC-AUC: {tr.metrics.rocAuc.toFixed(4)}
          </div>
        </div>
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <div className="text-xs text-slate-500">Precision (Attack)</div>
          <div className="text-3xl font-mono font-semibold tabular-nums text-slate-900 mt-1">
            {tr.metrics.precision.toFixed(2)}%
          </div>
          <div className="text-xs font-mono text-slate-500 mt-1">
            PR-AUC: {tr.metrics.prAuc.toFixed(4)}
          </div>
        </div>
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <div className="text-xs text-slate-500">Recall (Rare Attacks)</div>
          <div className="text-3xl font-mono font-semibold tabular-nums text-emerald-700 mt-1">
            {tr.metrics.recall.toFixed(2)}%
          </div>
          <div className="text-xs font-mono text-emerald-700 mt-1">
            +{(tr.metrics.recall - tr.baselineMetrics.recall).toFixed(1)}% vs baseline
          </div>
        </div>
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <div className="text-xs text-slate-500">F1-Score</div>
          <div className="text-3xl font-mono font-semibold tabular-nums text-blue-700 mt-1">
            {tr.metrics.f1Score.toFixed(2)}%
          </div>
          <div className="text-xs font-mono text-slate-500 mt-1">
            FPR: {tr.metrics.falsePositiveRate.toFixed(2)}%
          </div>
        </div>
      </div>

      {/* Confusion Matrix + Baseline Comparison */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-stretch">
        {/* Confusion Matrix */}
        <div className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-6 space-y-5">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Confusion Matrix</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Held-out test sequences ({totalTest} total) evaluated without SMOTE leakage.
            </p>
          </div>

          <div className="grid grid-cols-3 gap-2 text-xs text-center">
            <div />
            <div className="font-mono font-medium text-slate-500 py-1">Pred NORMAL</div>
            <div className="font-mono font-medium text-slate-500 py-1">Pred ATTACK</div>

            <div className="font-mono font-medium text-slate-500 flex items-center justify-end pr-2">
              Actual NORMAL
            </div>
            <div className="bg-emerald-50 border border-emerald-200 rounded-lg p-4">
              <div className="text-xs font-mono text-emerald-700">TN</div>
              <div className="text-2xl font-mono font-bold tabular-nums text-emerald-900 mt-1">
                {cm.tn}
              </div>
              <div className="text-[11px] font-mono text-emerald-700">
                {((cm.tn / totalTest) * 100).toFixed(1)}%
              </div>
            </div>
            <div className="bg-amber-50 border border-amber-200 rounded-lg p-4">
              <div className="text-xs font-mono text-amber-700">FP (False Alarm)</div>
              <div className="text-2xl font-mono font-bold tabular-nums text-amber-900 mt-1">
                {cm.fp}
              </div>
              <div className="text-[11px] font-mono text-amber-700">
                {((cm.fp / totalTest) * 100).toFixed(1)}%
              </div>
            </div>

            <div className="font-mono font-medium text-slate-500 flex items-center justify-end pr-2">
              Actual ATTACK
            </div>
            <div className="bg-rose-50 border border-rose-200 rounded-lg p-4">
              <div className="text-xs font-mono text-rose-700">FN (Missed)</div>
              <div className="text-2xl font-mono font-bold tabular-nums text-rose-900 mt-1">
                {cm.fn}
              </div>
              <div className="text-[11px] font-mono text-rose-700">
                {((cm.fn / totalTest) * 100).toFixed(1)}%
              </div>
            </div>
            <div className="bg-blue-50 border border-blue-200 rounded-lg p-4">
              <div className="text-xs font-mono text-blue-700">TP (Detected)</div>
              <div className="text-2xl font-mono font-bold tabular-nums text-blue-900 mt-1">
                {cm.tp}
              </div>
              <div className="text-[11px] font-mono text-blue-700">
                {((cm.tp / totalTest) * 100).toFixed(1)}%
              </div>
            </div>
          </div>
        </div>

        {/* Baseline vs DeepIDS Benchmark */}
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-6 space-y-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              DeepIDS vs. Unbalanced Cross-Entropy Baseline
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Measured on the identical held-out test set to quantify SMOTE-ENN + Focal Loss gain.
            </p>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                <tr>
                  <th className="py-2.5 px-4 font-medium">Metric</th>
                  <th className="py-2.5 px-4 font-medium text-right">Baseline (Unbalanced)</th>
                  <th className="py-2.5 px-4 font-medium text-right">DeepIDS (BiLSTM+Attn)</th>
                  <th className="py-2.5 px-4 font-medium text-right">Delta</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {(
                  [
                    ['Accuracy', tr.baselineMetrics.accuracy, tr.metrics.accuracy, '%'],
                    ['Precision', tr.baselineMetrics.precision, tr.metrics.precision, '%'],
                    ['Recall (Rare Attacks)', tr.baselineMetrics.recall, tr.metrics.recall, '%'],
                    ['F1-Score', tr.baselineMetrics.f1Score, tr.metrics.f1Score, '%'],
                    [
                      'False Positive Rate',
                      tr.baselineMetrics.falsePositiveRate,
                      tr.metrics.falsePositiveRate,
                      '%',
                      true,
                    ],
                    ['ROC-AUC', tr.baselineMetrics.rocAuc, tr.metrics.rocAuc, ''],
                  ] as Array<[string, number, number, string, boolean?]>
                ).map(([name, baseVal, newVal, unit, lowerBetter]) => {
                  const delta = newVal - baseVal;
                  const favorable = lowerBetter ? delta <= 0 : delta >= 0;
                  return (
                    <tr key={name} className="hover:bg-slate-50/70">
                      <td className="py-2.5 px-4 font-medium text-slate-800">{name}</td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                        {unit ? baseVal.toFixed(2) : baseVal.toFixed(4)}
                        {unit}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums font-semibold text-slate-900">
                        {unit ? newVal.toFixed(2) : newVal.toFixed(4)}
                        {unit}
                      </td>
                      <td
                        className={`py-2.5 px-4 text-right font-mono tabular-nums font-medium ${
                          favorable ? 'text-emerald-700' : 'text-amber-700'
                        }`}
                      >
                        {delta >= 0 ? '+' : ''}
                        {unit ? delta.toFixed(2) : delta.toFixed(4)}
                        {unit}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* ROC & PR Curves */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <CurvePlot
          title="Receiver Operating Characteristic (ROC)"
          xLabel="False Positive Rate"
          yLabel="True Positive Rate"
          points={tr.rocCurve}
          aucLabel={`AUC = ${tr.metrics.rocAuc.toFixed(4)}`}
          diagonal
        />
        <CurvePlot
          title="Precision-Recall Curve"
          xLabel="Recall"
          yLabel="Precision"
          points={tr.prCurve}
          aucLabel={`PR-AUC = ${tr.metrics.prAuc.toFixed(4)}`}
        />
      </div>

      {/* Sample Test Sequence Predictions */}
      <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Test Sequence Diagnostic Log
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Sample held-out test windows with predicted verdict and Bahdanau attention weights.
            </p>
          </div>
          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg no-print">
            {(
              [
                { id: 'all', label: 'All Samples' },
                { id: 'ATTACK', label: 'Attacks' },
                { id: 'NORMAL', label: 'Normal' },
                { id: 'errors', label: 'Misclassified' },
              ] as const
            ).map((f) => (
              <button
                key={f.id}
                type="button"
                onClick={() => setInspectFilter(f.id)}
                className={`px-3 py-1 text-xs font-medium rounded-md transition-colors cursor-pointer ${
                  inspectFilter === f.id
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {f.label}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
              <tr>
                <th className="py-2.5 px-4 font-medium">Seq #</th>
                <th className="py-2.5 px-4 font-medium">Actual Subtype</th>
                <th className="py-2.5 px-4 font-medium">Predicted</th>
                <th className="py-2.5 px-4 font-medium text-right">Attack Prob</th>
                <th className="py-2.5 px-4 font-medium">Attention Weights [t₁…t_T]</th>
                <th className="py-2.5 px-4 font-medium text-right">Outcome</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {filteredPredictions.length === 0 ? (
                <tr>
                  <td colSpan={6} className="py-8 text-center text-slate-500">
                    No test sequences match this filter.
                  </td>
                </tr>
              ) : (
                filteredPredictions.map((item) => (
                  <tr key={item.index} className="hover:bg-slate-50/70">
                    <td className="py-2 px-4 font-mono tabular-nums text-slate-500">
                      #{item.index + 1}
                    </td>
                    <td className="py-2 px-4 font-mono text-slate-800">{item.subtype}</td>
                    <td className="py-2 px-4 font-mono font-semibold">
                      <span
                        className={
                          item.predictedLabel === 'ATTACK' ? 'text-rose-700' : 'text-emerald-700'
                        }
                      >
                        {item.predictedLabel}
                      </span>
                    </td>
                    <td className="py-2 px-4 text-right font-mono tabular-nums text-slate-700">
                      {(item.attackProbability * 100).toFixed(2)}%
                    </td>
                    <td className="py-2 px-4 font-mono tabular-nums text-slate-500">
                      [{item.attentionWeights.map((w) => w.toFixed(2)).join(', ')}]
                    </td>
                    <td className="py-2 px-4 text-right font-mono">
                      <span className={item.correct ? 'text-emerald-700' : 'text-rose-700'}>
                        {item.correct ? 'Match' : 'Mismatch'}
                      </span>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Executive Summary Report Block */}
      <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
        <h2 className="text-base font-semibold text-slate-900">Final MVP Review Summary</h2>
        <p className="text-sm text-slate-700 leading-relaxed">
          On <strong>{session.dataset.name}</strong> ({session.dataset.rowCount} raw flows;{' '}
          {session.smoteEnn.imbalanceBefore}:1 initial imbalance), DeepIDS cleaned{' '}
          {session.preprocess.duplicatesRemoved} duplicate rows and{' '}
          {session.preprocess.missingImputed + session.preprocess.infinitiesFixed} missing/infinity
          artifacts, synthesized +{session.smoteEnn.smoteGenerated} minority attack vectors via
          SMOTE, and pruned {session.smoteEnn.ennRemovedNormal + session.smoteEnn.ennRemovedAttack}{' '}
          overlapping boundary samples via ENN on the training split. Trained for{' '}
          {tr.config.epochs} epochs with Focal Loss (γ={tr.config.focalGamma}, α=
          {tr.config.focalAlpha}), the Bidirectional LSTM with Bahdanau Attention achieved{' '}
          <strong className="font-mono">{tr.metrics.accuracy.toFixed(2)}%</strong> accuracy,{' '}
          <strong className="font-mono">{tr.metrics.recall.toFixed(2)}%</strong> attack recall, and{' '}
          <strong className="font-mono">{tr.metrics.f1Score.toFixed(2)}%</strong> F1-score at a{' '}
          <strong className="font-mono">{tr.metrics.falsePositiveRate.toFixed(2)}%</strong> false
          positive rate.
        </p>
      </div>
    </div>
  );
}

import { ArrowRight, Check, Database, Layers, ShieldAlert, ShieldCheck } from 'lucide-react';
import type { DatasetPresetId, PipelineSessionSnapshot } from '../types/deepids';

interface HomeViewProps {
  session: PipelineSessionSnapshot;
  loading: boolean;
  onNavigate: (tab: 'home' | 'dataset' | 'pipeline' | 'predict' | 'evaluation', pipelineStage?: 'preprocess' | 'smote' | 'train') => void;
  onLoadPreset: (presetId: DatasetPresetId) => void;
  onRunAll: () => void;
}

const PRESET_CARDS: Array<{
  id: DatasetPresetId;
  title: string;
  rows: string;
  imbalance: string;
  attacks: string;
}> = [
  {
    id: 'cicids2017',
    title: 'CICIDS-2017',
    rows: '968 flows · 14 cols',
    imbalance: '13.2% attack',
    attacks: 'DDoS, PortScan, Botnet, BruteForce, Infiltration',
  },
  {
    id: 'cicids2018',
    title: 'CICIDS-2018',
    rows: '968 flows · 14 cols',
    imbalance: '12.6% attack',
    attacks: 'DoS-Hulk, Bot, BruteForce-Web, SQL Injection',
  },
  {
    id: 'nslkdd',
    title: 'NSL-KDD',
    rows: '906 flows · 12 cols',
    imbalance: '12.1% attack',
    attacks: 'neptune, ipsweep, satan, guess_passwd, buffer_overflow',
  },
  {
    id: 'unsw_nb15',
    title: 'UNSW-NB15',
    rows: '927 flows · 13 cols',
    imbalance: '13.0% attack',
    attacks: 'Exploits, Fuzzers, Reconnaissance, Backdoor, Shellcode',
  },
];

const WORKFLOW_NODES: Array<{
  step: string;
  label: string;
  detail: string;
  targetTab: 'dataset' | 'pipeline' | 'predict' | 'evaluation';
  stage?: 'preprocess' | 'smote' | 'train';
}> = [
  { step: '01', label: 'Upload Dataset', detail: 'CSV ingestion & schema audit', targetTab: 'dataset' },
  { step: '02', label: 'Data Preprocessing', detail: 'Clean, encode & normalize', targetTab: 'pipeline', stage: 'preprocess' },
  { step: '03', label: 'SMOTE-ENN Balancing', detail: 'Oversample minority & clean noise', targetTab: 'pipeline', stage: 'smote' },
  { step: '04', label: 'Sequence Building', detail: 'Temporal sliding window [T, F]', targetTab: 'pipeline', stage: 'train' },
  { step: '05', label: 'BiLSTM + Attention', detail: 'Bidirectional context + Focal Loss', targetTab: 'pipeline', stage: 'train' },
  { step: '06', label: 'Attack Prediction', detail: 'NORMAL vs ATTACK inference', targetTab: 'predict' },
  { step: '07', label: 'Evaluation & Report', detail: 'Metrics, Confusion Matrix & export', targetTab: 'evaluation' },
];

export default function HomeView({
  session,
  loading,
  onNavigate,
  onLoadPreset,
  onRunAll,
}: HomeViewProps) {
  return (
    <div className="space-y-12">
      {/* Hero Split */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-stretch">
        <div className="lg:col-span-6 bg-white border border-slate-200 rounded-xl p-8 flex flex-col justify-between">
          <div className="space-y-5">
            <div className="text-xs font-mono text-slate-500 tracking-tight">
              Network Intrusion Detection · BiLSTM + Attention · SMOTE-ENN
            </div>
            <h1 className="text-3xl sm:text-4xl font-semibold tracking-tight text-slate-900 leading-[1.15] [text-wrap:balance]">
              Detect rare network intrusions while reducing false alarms
            </h1>
            <p className="text-base text-slate-600 leading-relaxed max-w-xl">
              DeepIDS is an end-to-end deep learning workbench for imbalanced network traffic. Upload
              flow datasets, clean and normalize features, balance minority attack signatures with
              SMOTE-ENN, and train a Bidirectional LSTM with Additive Attention and Focal Loss.
            </p>
          </div>

          <div className="pt-8 mt-8 border-t border-slate-100 flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={() => onNavigate('dataset')}
              className="inline-flex items-center gap-2 px-5 py-2.5 text-sm font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Upload Dataset
              <ArrowRight className="w-4 h-4" />
            </button>
            <button
              type="button"
              disabled={loading}
              onClick={onRunAll}
              className="inline-flex items-center gap-2 px-5 py-2.5 text-sm font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 rounded-lg transition-colors whitespace-nowrap shrink-0 disabled:opacity-50 cursor-pointer"
            >
              {loading ? 'Running End-to-End Pipeline...' : 'Run Benchmark Pipeline'}
            </button>
          </div>
        </div>

        {/* Interactive Architecture Workflow Diagram */}
        <div className="lg:col-span-6 bg-white border border-slate-200 rounded-xl p-8 flex flex-col justify-between">
          <div className="flex items-center justify-between mb-5">
            <h2 className="text-base font-semibold text-slate-900">
              End-to-End Pipeline Architecture
            </h2>
            <span className="text-xs font-mono text-slate-500">
              Click any stage to open
            </span>
          </div>

          <div className="space-y-2">
            {WORKFLOW_NODES.map((node) => {
              const isComplete =
                (node.step === '01' && Boolean(session.dataset)) ||
                (node.step === '02' && Boolean(session.preprocess)) ||
                (node.step === '03' && Boolean(session.smoteEnn)) ||
                ((node.step === '04' || node.step === '05' || node.step === '06' || node.step === '07') &&
                  Boolean(session.training));

              return (
                <button
                  key={node.step}
                  type="button"
                  onClick={() => onNavigate(node.targetTab, node.stage)}
                  className="w-full text-left flex items-center justify-between px-4 py-2.5 rounded-lg border border-slate-200 hover:border-blue-400 hover:bg-slate-50 transition-colors cursor-pointer group"
                >
                  <div className="flex items-center gap-4 min-w-0">
                    <span className="text-xs font-mono tabular-nums text-slate-400 w-5 shrink-0">
                      {node.step}
                    </span>
                    <span className="text-sm font-medium text-slate-900 group-hover:text-blue-700 whitespace-nowrap">
                      {node.label}
                    </span>
                    <span className="text-xs text-slate-500 truncate hidden sm:inline">
                      {node.detail}
                    </span>
                  </div>
                  <div className="flex items-center gap-2 shrink-0 ml-3">
                    {isComplete ? (
                      <span className="inline-flex items-center gap-1 text-xs font-mono text-emerald-700">
                        <Check className="w-3.5 h-3.5" />
                        Ready
                      </span>
                    ) : (
                      <ArrowRight className="w-3.5 h-3.5 text-slate-400 group-hover:text-blue-700 transition-colors" />
                    )}
                  </div>
                </button>
              );
            })}
          </div>

          {/* Decision Output Fork */}
          <div className="mt-5 pt-4 border-t border-slate-100 grid grid-cols-2 gap-4">
            <div className="flex items-center gap-3 px-3 py-2 rounded-lg bg-emerald-50/70 border border-emerald-200">
              <ShieldCheck className="w-4 h-4 text-emerald-700 shrink-0" />
              <div>
                <div className="text-xs font-mono font-semibold text-emerald-800">NORMAL</div>
                <div className="text-xs text-emerald-700">Benign traffic verified</div>
              </div>
            </div>
            <div className="flex items-center gap-3 px-3 py-2 rounded-lg bg-rose-50/70 border border-rose-200">
              <ShieldAlert className="w-4 h-4 text-rose-700 shrink-0" />
              <div>
                <div className="text-xs font-mono font-semibold text-rose-800">ATTACK</div>
                <div className="text-xs text-rose-700">Malicious flow flagged</div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Supported Benchmark Datasets Strip */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <div>
            <h2 className="text-xl font-semibold text-slate-900">
              Supported Benchmark Datasets
            </h2>
            <p className="text-sm text-slate-600 mt-1">
              Load any standard intrusion benchmark directly into the session or upload a custom CSV file.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('dataset')}
            className="text-sm font-medium text-blue-700 hover:underline cursor-pointer whitespace-nowrap"
          >
            Or upload custom CSV
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {PRESET_CARDS.map((card) => {
            const isLoaded = session.dataset?.source === card.id;
            return (
              <div
                key={card.id}
                className="bg-white border border-slate-200 rounded-xl p-5 flex flex-col justify-between"
              >
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="text-base font-semibold text-slate-900">{card.title}</h3>
                    {isLoaded && (
                      <span className="text-xs font-mono text-emerald-700">Active</span>
                    )}
                  </div>
                  <div className="text-xs font-mono tabular-nums text-slate-500">
                    {card.rows} · {card.imbalance}
                  </div>
                  <p className="text-xs text-slate-600 leading-relaxed pt-1">
                    {card.attacks}
                  </p>
                </div>

                <button
                  type="button"
                  disabled={loading}
                  onClick={() => onLoadPreset(card.id)}
                  className="mt-5 w-full inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium rounded-lg border border-slate-200 text-slate-800 hover:bg-slate-50 hover:border-slate-300 transition-colors cursor-pointer disabled:opacity-50"
                >
                  <Database className="w-3.5 h-3.5 text-slate-500" />
                  {isLoaded ? 'Reload Dataset' : 'Load Dataset'}
                </button>
              </div>
            );
          })}
        </div>
      </section>

      {/* MVP Scope & Architecture Matrix */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-6">
          <div className="flex items-center gap-2 mb-4">
            <Layers className="w-4 h-4 text-blue-700" />
            <h2 className="text-base font-semibold text-slate-900">
              DeepIDS Core Methodology
            </h2>
          </div>
          <div className="divide-y divide-slate-100 text-sm">
            <div className="py-3 grid grid-cols-12 gap-4">
              <div className="col-span-4 font-medium text-slate-900">Class Balancing</div>
              <div className="col-span-8 text-slate-600">
                SMOTE synthesizes k-nearest minority attack vectors in standardized space, followed
                by Edited Nearest Neighbors (ENN) to remove borderline majority/noise overlap on
                the training split only.
              </div>
            </div>
            <div className="py-3 grid grid-cols-12 gap-4">
              <div className="col-span-4 font-medium text-slate-900">Sequence Model</div>
              <div className="col-span-8 text-slate-600">
                Sliding temporal flow windows feed a Bidirectional LSTM capturing both forward and
                backward traffic dependencies across consecutive flows.
              </div>
            </div>
            <div className="py-3 grid grid-cols-12 gap-4">
              <div className="col-span-4 font-medium text-slate-900">Attention & Loss</div>
              <div className="col-span-8 text-slate-600">
                Additive Bahdanau Attention weights critical anomalous timesteps, trained with Focal
                Loss to concentrate gradient updates on hard, rare attack patterns.
              </div>
            </div>
          </div>
        </div>

        <div className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-6 space-y-5">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              MVP Scope & Boundaries
            </h2>
            <p className="text-xs text-slate-500 mt-1">
              Offline dataset-driven intrusion detection pipeline.
            </p>
          </div>

          <div className="space-y-3 text-sm">
            <div className="font-medium text-slate-900">Included in MVP</div>
            <ul className="space-y-1.5 text-xs text-slate-600">
              <li>01. CSV dataset upload & benchmark presets (CICIDS, NSL-KDD, UNSW-NB15)</li>
              <li>02. Data cleaning, encoding, and Standard/MinMax normalization</li>
              <li>03. SMOTE-ENN class balancing with 2D PCA cluster inspection</li>
              <li>04. Sequence building, BiLSTM + Attention training with Focal Loss</li>
              <li>05. Normal vs Attack flow prediction, evaluation dashboard & report export</li>
            </ul>
          </div>

          <div className="pt-4 border-t border-slate-100 space-y-2 text-sm">
            <div className="font-medium text-slate-900">Future Enhancements (Excluded)</div>
            <p className="text-xs text-slate-500 leading-relaxed">
              Live network packet sniffing, real-time inline blocking, firewall rule integration,
              and automated SIEM security alerting are out of scope for this MVP.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}

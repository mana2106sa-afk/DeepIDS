import { useEffect, useState } from 'react';
import DatasetView from './components/DatasetView';
import EvaluationView from './components/EvaluationView';
import HomeView from './components/HomeView';
import PipelineView from './components/PipelineView';
import PredictView from './components/PredictView';
import type {
  DatasetPresetId,
  PipelineSessionSnapshot,
  PreprocessConfig,
  SmoteEnnConfig,
  TrainConfig,
} from './types/deepids';

type ActiveTab = 'home' | 'dataset' | 'pipeline' | 'predict' | 'evaluation';
type PipelineStage = 'preprocess' | 'smote' | 'train';

const EMPTY_SESSION: PipelineSessionSnapshot = {
  dataset: null,
  preprocess: null,
  smoteEnn: null,
  training: null,
};

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('home');
  const [pipelineStage, setPipelineStage] = useState<PipelineStage>('preprocess');
  const [session, setSession] = useState<PipelineSessionSnapshot>(EMPTY_SESSION);
  const [loadingStage, setLoadingStage] = useState<string | null>(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  useEffect(() => {
    fetch('/api/session')
      .then((res) => (res.ok ? res.json() : EMPTY_SESSION))
      .then((data: PipelineSessionSnapshot) => {
        setSession(data);
      })
      .catch(() => {
        // Ignore initial fetch failure if server is still warming up
      });
  }, []);

  const handleNavigate = (tab: ActiveTab, stage?: PipelineStage) => {
    setErrorBanner(null);
    setActiveTab(tab);
    if (stage) setPipelineStage(stage);
  };

  const handleLoadPreset = async (presetId: DatasetPresetId) => {
    setLoadingStage('dataset');
    setErrorBanner(null);
    try {
      const res = await fetch('/api/dataset/preset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ presetId }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Failed to load benchmark dataset.');
      setSession(data.session as PipelineSessionSnapshot);
      setActiveTab('dataset');
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : 'Failed to load dataset.');
    } finally {
      setLoadingStage(null);
    }
  };

  const handleUploadCsv = async (csvText: string, fileName: string) => {
    setLoadingStage('dataset');
    setErrorBanner(null);
    try {
      const res = await fetch('/api/dataset/upload', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ csvText, fileName }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Failed to parse CSV file.');
      setSession(data.session as PipelineSessionSnapshot);
      setActiveTab('dataset');
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to upload CSV.';
      setErrorBanner(msg);
      throw err;
    } finally {
      setLoadingStage(null);
    }
  };

  const handleRunPreprocess = async (config: PreprocessConfig) => {
    setLoadingStage('preprocess');
    setErrorBanner(null);
    try {
      const res = await fetch('/api/preprocess', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Preprocessing failed.');
      setSession(data.session as PipelineSessionSnapshot);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : 'Preprocessing failed.');
    } finally {
      setLoadingStage(null);
    }
  };

  const handleRunSmoteEnn = async (config: SmoteEnnConfig) => {
    setLoadingStage('smote');
    setErrorBanner(null);
    try {
      const res = await fetch('/api/smote-enn', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'SMOTE-ENN balancing failed.');
      setSession(data.session as PipelineSessionSnapshot);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : 'SMOTE-ENN balancing failed.');
    } finally {
      setLoadingStage(null);
    }
  };

  const handleRunTrain = async (config: TrainConfig) => {
    setLoadingStage('train');
    setErrorBanner(null);
    try {
      const res = await fetch('/api/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'BiLSTM training failed.');
      setSession(data.session as PipelineSessionSnapshot);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : 'BiLSTM training failed.');
    } finally {
      setLoadingStage(null);
    }
  };

  const handleRunAll = async () => {
    setLoadingStage('all');
    setErrorBanner(null);
    try {
      const res = await fetch('/api/run-all', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ presetId: session.dataset?.source === 'uploaded_csv' ? undefined : session.dataset?.source }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Pipeline execution failed.');
      setSession(data.session as PipelineSessionSnapshot);
      setActiveTab('evaluation');
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : 'Pipeline execution failed.');
    } finally {
      setLoadingStage(null);
    }
  };

  const navItems: Array<{ id: ActiveTab; label: string }> = [
    { id: 'home', label: 'Overview' },
    { id: 'dataset', label: 'Dataset' },
    { id: 'pipeline', label: 'Pipeline' },
    { id: 'predict', label: 'Predict' },
    { id: 'evaluation', label: 'Evaluation' },
  ];

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Three-Zone Top Bar */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-30">
        <div className="max-w-[1360px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
          <button
            type="button"
            onClick={() => handleNavigate('home')}
            className="text-lg font-display font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0 cursor-pointer"
          >
            DeepIDS
          </button>

          <nav className="flex items-center gap-6 overflow-x-auto">
            {navItems.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleNavigate(item.id)}
                  className={`py-1 text-sm font-medium transition-colors whitespace-nowrap shrink-0 border-b-2 cursor-pointer ${
                    active
                      ? 'text-slate-900 border-blue-700'
                      : 'text-slate-600 border-transparent hover:text-slate-900'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          <div className="shrink-0">
            {session.training ? (
              <button
                type="button"
                onClick={() => handleNavigate('evaluation')}
                className="px-4 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                View Report
              </button>
            ) : (
              <button
                type="button"
                disabled={loadingStage === 'all'}
                onClick={() => void handleRunAll()}
                className="px-4 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors whitespace-nowrap shrink-0 disabled:opacity-50 cursor-pointer"
              >
                {loadingStage === 'all' ? 'Running Pipeline...' : 'Run Pipeline'}
              </button>
            )}
          </div>
        </div>
      </header>

      <main className="flex-1 w-full max-w-[1360px] mx-auto px-6 py-8">
        {errorBanner && (
          <div className="mb-6 bg-rose-50 border border-rose-200 text-rose-800 text-sm rounded-xl px-4 py-3 flex items-center justify-between gap-4">
            <span>{errorBanner}</span>
            <button
              type="button"
              onClick={() => setErrorBanner(null)}
              className="text-xs font-medium underline cursor-pointer shrink-0"
            >
              Dismiss
            </button>
          </div>
        )}

        {activeTab === 'home' && (
          <HomeView
            session={session}
            loading={loadingStage !== null}
            onNavigate={handleNavigate}
            onLoadPreset={handleLoadPreset}
            onRunAll={handleRunAll}
          />
        )}

        {activeTab === 'dataset' && (
          <DatasetView
            dataset={session.dataset}
            loading={loadingStage === 'dataset'}
            onLoadPreset={handleLoadPreset}
            onUploadCsv={handleUploadCsv}
            onProceedToPreprocess={() => handleNavigate('pipeline', 'preprocess')}
          />
        )}

        {activeTab === 'pipeline' && (
          <PipelineView
            stage={pipelineStage}
            onStageChange={setPipelineStage}
            session={session}
            loadingStage={loadingStage}
            onRunPreprocess={handleRunPreprocess}
            onRunSmoteEnn={handleRunSmoteEnn}
            onRunTrain={handleRunTrain}
            onGoToDataset={() => handleNavigate('dataset')}
            onGoToPredict={() => handleNavigate('predict')}
            onGoToEvaluation={() => handleNavigate('evaluation')}
          />
        )}

        {activeTab === 'predict' && (
          <PredictView
            session={session}
            onGoToTraining={() => handleNavigate('pipeline', 'train')}
          />
        )}

        {activeTab === 'evaluation' && (
          <EvaluationView
            session={session}
            onGoToTraining={() => handleNavigate('pipeline', 'train')}
          />
        )}
      </main>

      <footer className="border-t border-slate-200 bg-white mt-12 no-print">
        <div className="max-w-[1360px] mx-auto px-6 py-4 flex flex-wrap items-center justify-between gap-4 text-xs text-slate-500">
          <span>DeepIDS · Network Intrusion Detection Workbench</span>
          <span>SMOTE-ENN · Bidirectional LSTM · Bahdanau Attention · Focal Loss</span>
        </div>
      </footer>
    </div>
  );
}

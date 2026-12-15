import { useRef, useState } from 'react';
import { ArrowRight, Download, FileSpreadsheet, Upload } from 'lucide-react';
import type { DatasetPresetId, DatasetSummary } from '../types/deepids';

interface DatasetViewProps {
  dataset: DatasetSummary | null;
  loading: boolean;
  onLoadPreset: (presetId: DatasetPresetId) => Promise<void>;
  onUploadCsv: (csvText: string, fileName: string) => Promise<void>;
  onProceedToPreprocess: () => void;
}

const PRESETS: Array<{ id: DatasetPresetId; label: string; subtitle: string }> = [
  { id: 'cicids2017', label: 'CICIDS-2017', subtitle: 'DDoS, PortScan, Botnet, Infiltration' },
  { id: 'cicids2018', label: 'CICIDS-2018', subtitle: 'DoS-Hulk, SQL Injection, BruteForce' },
  { id: 'nslkdd', label: 'NSL-KDD', subtitle: 'neptune, ipsweep, satan, U2R/R2L' },
  { id: 'unsw_nb15', label: 'UNSW-NB15', subtitle: 'Exploits, Fuzzers, Backdoor, Shellcode' },
];

export default function DatasetView({
  dataset,
  loading,
  onLoadPreset,
  onUploadCsv,
  onProceedToPreprocess,
}: DatasetViewProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  const handleFile = async (file: File) => {
    setLocalError(null);
    if (!file.name.toLowerCase().endsWith('.csv')) {
      setLocalError('Please select a valid .csv network flow file.');
      return;
    }
    const text = await file.text();
    try {
      await onUploadCsv(text, file.name);
    } catch (err) {
      setLocalError(err instanceof Error ? err.message : 'Failed to parse CSV file.');
    }
  };

  const handleDownloadSampleCsv = () => {
    const sampleCsv = [
      'Protocol,Flow Duration,Total Fwd Packets,Total Bwd Packets,Fwd Packet Length Mean,Bwd Packet Length Mean,Flow Bytes/s,Flow Packets/s,Flow IAT Mean,SYN Flag Count,ACK Flag Count,Label',
      'TCP,41200,8,7,180.5,295.0,13400,45.2,4900,0,5,BENIGN',
      'UDP,18500,4,4,92.0,115.0,8400,28.5,3100,0,0,BENIGN',
      'TCP,52300,11,9,210.4,340.2,16200,52.0,5100,1,7,BENIGN',
      'TCP,39800,7,6,165.0,275.0,12100,39.4,4400,0,4,BENIGN',
      'TCP,7800,46,2,62.0,40.0,96000,720.0,290,4,1,DDoS',
      'TCP,8100,49,1,60.0,40.0,99500,750.0,260,5,1,DDoS',
      'TCP,7400,42,2,64.5,42.0,88400,685.0,310,4,1,DDoS',
      'TCP,340,2,1,44.0,40.0,71000,1490.0,95,1,0,PortScan',
      'TCP,310,2,1,42.0,40.0,69200,1520.0,88,1,0,PortScan',
      'TCP,45600,10,8,195.0,310.0,15100,47.0,4600,0,6,BENIGN',
      'TCP,43100,9,8,175.0,288.0,13800,42.5,4700,0,5,BENIGN',
      'TCP,64000,16,12,380.0,450.0,37500,95.0,2700,1,9,Infiltration',
      'TCP,66500,15,11,405.0,475.0,39200,91.0,2550,1,8,Infiltration',
      'TCP,44200,8,7,188.0,304.0,14100,44.0,4800,0,5,BENIGN',
      'TCP,40900,9,8,172.0,290.0,13200,41.8,4550,0,6,BENIGN',
      'UDP,21400,5,5,105.0,130.0,9100,31.2,3400,0,0,BENIGN',
    ].join('\n');

    const blob = new Blob([sampleCsv], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'deepids_sample_traffic.csv';
    a.click();
    URL.revokeObjectURL(url);
  };

  const previewCols = dataset ? dataset.columns.slice(0, 8).map((c) => c.name) : [];

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
      {/* Left Rail: Upload & Preset Selector */}
      <aside className="lg:col-span-4 space-y-6">
        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Upload Traffic CSV</h2>
            <p className="text-xs text-slate-500 mt-1">
              Supports flow CSVs with numeric/categorical features and a target label column (Label, class, attack_cat).
            </p>
          </div>

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              const file = e.dataTransfer.files?.[0];
              if (file) void handleFile(file);
            }}
            onClick={() => fileInputRef.current?.click()}
            className={`border border-dashed rounded-lg p-6 text-center cursor-pointer transition-colors ${
              dragActive
                ? 'border-blue-600 bg-blue-50/50'
                : 'border-slate-300 hover:border-slate-400 bg-slate-50/50'
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv,text/csv"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void handleFile(file);
                e.target.value = '';
              }}
            />
            <Upload className="w-5 h-5 text-slate-500 mx-auto mb-2" />
            <div className="text-sm font-medium text-slate-800">
              Drop CSV file here or browse
            </div>
            <div className="text-xs text-slate-500 mt-1">
              Up to 5,000 rows processed in session
            </div>
          </div>

          {localError && (
            <div className="text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded-lg px-3 py-2">
              {localError}
            </div>
          )}

          <button
            type="button"
            onClick={handleDownloadSampleCsv}
            className="w-full inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-lg transition-colors cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            Download Sample CSV Template
          </button>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Benchmark Datasets</h2>
            <p className="text-xs text-slate-500 mt-1">
              Pre-configured imbalanced network intrusion benchmarks.
            </p>
          </div>

          <div className="space-y-2">
            {PRESETS.map((preset) => {
              const active = dataset?.source === preset.id;
              return (
                <button
                  key={preset.id}
                  type="button"
                  disabled={loading}
                  onClick={() => void onLoadPreset(preset.id)}
                  className={`w-full text-left px-3.5 py-2.5 rounded-lg border transition-colors cursor-pointer disabled:opacity-50 ${
                    active
                      ? 'border-blue-600 bg-blue-50/50'
                      : 'border-slate-200 hover:border-slate-300 bg-white'
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-sm font-medium text-slate-900">{preset.label}</span>
                    {active && (
                      <span className="text-xs font-mono text-blue-700">Loaded</span>
                    )}
                  </div>
                  <div className="text-xs text-slate-500 mt-0.5">{preset.subtitle}</div>
                </button>
              );
            })}
          </div>
        </div>
      </aside>

      {/* Right Stage: Dataset Inspection */}
      <div className="lg:col-span-8 space-y-6">
        {!dataset ? (
          <div className="bg-white border border-slate-200 rounded-xl p-12 text-center space-y-4">
            <FileSpreadsheet className="w-8 h-8 text-slate-400 mx-auto" />
            <div className="space-y-1">
              <h3 className="text-lg font-semibold text-slate-900">No dataset loaded</h3>
              <p className="text-sm text-slate-500 max-w-md mx-auto">
                Upload a network traffic CSV or load one of the benchmark datasets on the left to
                inspect column schemas, class imbalance, and raw flow records.
              </p>
            </div>
            <button
              type="button"
              disabled={loading}
              onClick={() => void onLoadPreset('cicids2017')}
              className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors cursor-pointer"
            >
              Load CICIDS-2017 Benchmark
            </button>
          </div>
        ) : (
          <>
            {/* Header + Proceed CTA */}
            <div className="bg-white border border-slate-200 rounded-xl p-6 flex flex-wrap items-center justify-between gap-4">
              <div>
                <div className="text-xs font-mono text-slate-500">
                  Target Column: {dataset.targetColumn} · Source: {dataset.source}
                </div>
                <h2 className="text-xl font-semibold text-slate-900 mt-1">{dataset.name}</h2>
                <p className="text-sm text-slate-600 mt-1">{dataset.description}</p>
              </div>
              <button
                type="button"
                onClick={onProceedToPreprocess}
                className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                Proceed to Preprocessing
                <ArrowRight className="w-4 h-4" />
              </button>
            </div>

            {/* 4 Key Telemetry Readouts */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
              <div className="bg-white border border-slate-200 rounded-xl p-4">
                <div className="text-xs text-slate-500">Total Flow Records</div>
                <div className="text-2xl font-mono font-semibold tabular-nums text-slate-900 mt-1">
                  {dataset.rowCount.toLocaleString()}
                </div>
                <div className="text-xs font-mono text-slate-500 mt-1">
                  {dataset.columnCount} features
                </div>
              </div>
              <div className="bg-white border border-slate-200 rounded-xl p-4">
                <div className="text-xs text-slate-500">Normal vs Attack</div>
                <div className="text-2xl font-mono font-semibold tabular-nums text-slate-900 mt-1">
                  {dataset.normalCount} / {dataset.attackCount}
                </div>
                <div className="text-xs font-mono text-amber-700 mt-1">
                  {dataset.imbalanceRatio}:1 ratio
                </div>
              </div>
              <div className="bg-white border border-slate-200 rounded-xl p-4">
                <div className="text-xs text-slate-500">Missing / Inf Cells</div>
                <div className="text-2xl font-mono font-semibold tabular-nums text-slate-900 mt-1">
                  {dataset.missingCells + dataset.infinityCells}
                </div>
                <div className="text-xs font-mono text-slate-500 mt-1">
                  {dataset.missingCells} NaN · {dataset.infinityCells} Inf
                </div>
              </div>
              <div className="bg-white border border-slate-200 rounded-xl p-4">
                <div className="text-xs text-slate-500">Duplicate Flows</div>
                <div className="text-2xl font-mono font-semibold tabular-nums text-slate-900 mt-1">
                  {dataset.duplicateRows}
                </div>
                <div className="text-xs font-mono text-slate-500 mt-1">
                  Flagged for cleanup
                </div>
              </div>
            </div>

            {/* Class Distribution Breakdown */}
            <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
              <div className="flex items-center justify-between">
                <h3 className="text-base font-semibold text-slate-900">
                  Class & Attack Subtype Imbalance
                </h3>
                <span className="text-xs font-mono tabular-nums text-slate-500">
                  {dataset.attackSubtypes.length} distinct classes
                </span>
              </div>
              <div className="space-y-3">
                {dataset.attackSubtypes.map((sub) => (
                  <div key={sub.name} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-slate-800">
                        {sub.name}{' '}
                        <span className="text-slate-400 font-normal">
                          · {sub.isAttack ? 'Attack' : 'Normal'}
                        </span>
                      </span>
                      <span className="font-mono tabular-nums text-slate-600">
                        {sub.count} flows ({sub.percentage}%)
                      </span>
                    </div>
                    <div className="w-full h-2 bg-slate-100 rounded-full overflow-hidden">
                      <div
                        className={`h-full rounded-full ${
                          sub.isAttack ? 'bg-rose-600' : 'bg-emerald-600'
                        }`}
                        style={{ width: `${Math.max(2, sub.percentage)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Schema & Statistics Table */}
            <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
              <div className="px-6 py-4 border-b border-slate-200 flex items-center justify-between">
                <h3 className="text-base font-semibold text-slate-900">Feature Schema Audit</h3>
                <span className="text-xs font-mono text-slate-500">
                  {dataset.columns.length} columns
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                    <tr>
                      <th className="py-2.5 px-4 font-medium">Column</th>
                      <th className="py-2.5 px-4 font-medium">Type</th>
                      <th className="py-2.5 px-4 font-medium text-right">Unique</th>
                      <th className="py-2.5 px-4 font-medium text-right">Missing / Inf</th>
                      <th className="py-2.5 px-4 font-medium text-right">Mean</th>
                      <th className="py-2.5 px-4 font-medium text-right">Range</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {dataset.columns.map((col) => (
                      <tr key={col.name} className="hover:bg-slate-50/70">
                        <td className="py-2 px-4 font-mono font-medium text-slate-800">
                          {col.name}
                        </td>
                        <td className="py-2 px-4 text-slate-600 capitalize">{col.type}</td>
                        <td className="py-2 px-4 text-right font-mono tabular-nums text-slate-700">
                          {col.uniqueCount}
                        </td>
                        <td className="py-2 px-4 text-right font-mono tabular-nums text-slate-700">
                          {col.missingCount + col.infinityCount}
                        </td>
                        <td className="py-2 px-4 text-right font-mono tabular-nums text-slate-700">
                          {col.mean !== undefined ? col.mean.toFixed(2) : '—'}
                        </td>
                        <td className="py-2 px-4 text-right font-mono tabular-nums text-slate-600">
                          {col.min !== undefined && col.max !== undefined
                            ? `${col.min.toFixed(1)} – ${col.max.toFixed(1)}`
                            : col.sampleValues.slice(0, 2).join(', ')}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Raw Preview Rows */}
            <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
              <div className="px-6 py-4 border-b border-slate-200 flex items-center justify-between">
                <h3 className="text-base font-semibold text-slate-900">Raw Traffic Sample</h3>
                <span className="text-xs font-mono text-slate-500">
                  First {dataset.previewRows.length} rows
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                    <tr>
                      {previewCols.map((col) => (
                        <th key={col} className="py-2.5 px-3 font-medium whitespace-nowrap">
                          {col}
                        </th>
                      ))}
                      <th className="py-2.5 px-3 font-medium whitespace-nowrap">
                        {dataset.targetColumn}
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {dataset.previewRows.map((row, rIdx) => (
                      <tr key={rIdx} className="hover:bg-slate-50/70">
                        {previewCols.map((col) => (
                          <td
                            key={col}
                            className="py-2 px-3 font-mono tabular-nums text-slate-700 whitespace-nowrap"
                          >
                            {row[col] === null || row[col] === undefined ? 'NaN' : String(row[col])}
                          </td>
                        ))}
                        <td className="py-2 px-3 font-mono font-medium text-slate-900 whitespace-nowrap">
                          {String(row[dataset.targetColumn] ?? '')}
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
  );
}

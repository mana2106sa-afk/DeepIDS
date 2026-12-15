export type DatasetPresetId = 'cicids2017' | 'cicids2018' | 'nslkdd' | 'unsw_nb15';

export type RawFlowValue = string | number | null;
export type RawFlowRecord = Record<string, RawFlowValue>;

export interface ColumnProfile {
  name: string;
  type: 'numeric' | 'categorical' | 'identifier' | 'target';
  missingCount: number;
  infinityCount: number;
  uniqueCount: number;
  min?: number;
  max?: number;
  mean?: number;
  sampleValues: string[];
}

export interface AttackSubtypeCount {
  name: string;
  count: number;
  percentage: number;
  isAttack: boolean;
}

export interface DatasetSummary {
  id: string;
  name: string;
  source: DatasetPresetId | 'uploaded_csv';
  description: string;
  rowCount: number;
  columnCount: number;
  targetColumn: string;
  normalCount: number;
  attackCount: number;
  imbalanceRatio: number;
  missingCells: number;
  infinityCells: number;
  duplicateRows: number;
  columns: ColumnProfile[];
  attackSubtypes: AttackSubtypeCount[];
  previewRows: RawFlowRecord[];
}

export type ScalerType = 'standard' | 'minmax';
export type MissingStrategy = 'median' | 'drop';
export type EncodingStrategy = 'frequency' | 'onehot';

export interface PreprocessConfig {
  scaler: ScalerType;
  missingStrategy: MissingStrategy;
  encoding: EncodingStrategy;
  dropDuplicates: boolean;
  dropIdentifiers: boolean;
  selectedFeatures?: string[];
}

export interface FeatureStatDelta {
  feature: string;
  rawMean: number;
  rawStd: number;
  rawMin: number;
  rawMax: number;
  normMean: number;
  normStd: number;
  normMin: number;
  normMax: number;
}

export interface PreprocessResult {
  originalRows: number;
  cleanedRows: number;
  duplicatesRemoved: number;
  missingImputed: number;
  infinitiesFixed: number;
  droppedColumns: string[];
  encodedCategoricalColumns: string[];
  featureNames: string[];
  scaler: ScalerType;
  normalCount: number;
  attackCount: number;
  featureStats: FeatureStatDelta[];
  normalizedPreview: Array<Record<string, number | string>>;
}

export interface SmoteEnnConfig {
  kNeighbors: number;
  targetRatio: number;
  ennNeighbors: number;
  enableEnn: boolean;
  ennMode: 'all' | 'majority';
  testSplitRatio: number;
}

export interface ScatterProjectionPoint {
  x: number;
  y: number;
  category: 'original_normal' | 'original_attack' | 'smote_synthetic' | 'enn_removed';
  subtype: string;
}

export interface SmoteEnnResult {
  trainBeforeNormal: number;
  trainBeforeAttack: number;
  testNormal: number;
  testAttack: number;
  smoteGenerated: number;
  ennRemovedNormal: number;
  ennRemovedAttack: number;
  trainAfterNormal: number;
  trainAfterAttack: number;
  imbalanceBefore: number;
  imbalanceAfter: number;
  projectionPoints: ScatterProjectionPoint[];
  pcaExplainedVariance: [number, number];
}

export interface TrainConfig {
  windowSize: number;
  hiddenUnits: number;
  epochs: number;
  learningRate: number;
  batchSize: number;
  validationSplit: number;
  focalGamma: number;
  focalAlpha: number;
}

export interface EpochMetric {
  epoch: number;
  trainLoss: number;
  valLoss: number;
  trainAccuracy: number;
  valAccuracy: number;
  valF1: number;
  valAttackRecall: number;
  gradNorm: number;
}

export interface ConfusionMatrix {
  tn: number;
  fp: number;
  fn: number;
  tp: number;
}

export interface ClassificationMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  falsePositiveRate: number;
  specificity: number;
  rocAuc: number;
  prAuc: number;
}

export interface CurvePoint {
  x: number;
  y: number;
  threshold?: number;
}

export interface FeatureImportanceItem {
  feature: string;
  importance: number;
}

export interface TestSequencePrediction {
  index: number;
  actualLabel: 'NORMAL' | 'ATTACK';
  predictedLabel: 'NORMAL' | 'ATTACK';
  attackProbability: number;
  subtype: string;
  correct: boolean;
  attentionWeights: number[];
  rawSnapshot: Record<string, number | string>;
}

export interface TrainingResult {
  modelId: string;
  architecture: string;
  sequenceTrainShape: [number, number, number];
  sequenceValShape: [number, number, number];
  sequenceTestShape: [number, number, number];
  parameterCount: number;
  trainingDurationMs: number;
  config: TrainConfig;
  epochHistory: EpochMetric[];
  confusionMatrix: ConfusionMatrix;
  metrics: ClassificationMetrics;
  baselineMetrics: ClassificationMetrics;
  baselineConfusionMatrix: ConfusionMatrix;
  rocCurve: CurvePoint[];
  prCurve: CurvePoint[];
  meanAttentionByTimestep: {
    normal: number[];
    attack: number[];
  };
  featureImportance: FeatureImportanceItem[];
  testPredictions: TestSequencePrediction[];
}

export interface FeatureContribution {
  feature: string;
  value: number;
  zScore: number;
  contribution: number;
}

export interface PredictionResult {
  label: 'NORMAL' | 'ATTACK';
  attackProbability: number;
  normalProbability: number;
  confidence: number;
  focalLossMargin: number;
  decisionThreshold: number;
  attentionWeights: number[];
  topFeatures: FeatureContribution[];
  latencyMs: number;
}

export interface BatchPredictionRow {
  rowIndex: number;
  label: 'NORMAL' | 'ATTACK';
  attackProbability: number;
  confidence: number;
  actualLabel?: string;
  matched?: boolean;
  summary: Record<string, string | number>;
}

export interface PipelineSessionSnapshot {
  dataset: DatasetSummary | null;
  preprocess: PreprocessResult | null;
  smoteEnn: SmoteEnnResult | null;
  training: TrainingResult | null;
}

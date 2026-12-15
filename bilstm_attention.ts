export {
  predictFlowSequence,
  trainBiLstmAttention,
  type TrainedBiLstmModel,
  type TrainingBundle,
} from '../server/ml/bilstmAttention.ts';

export const DEEPIDS_MODEL_REGISTRY = [
  {
    id: 'bilstm-attention-focal',
    name: 'Bidirectional LSTM + Bahdanau Attention (Focal Loss)',
    role: 'Primary Intrusion Classifier',
    balancing: 'SMOTE-ENN (Training Split Only)',
    loss: 'Focal Loss (gamma=2.0, alpha=0.75)',
  },
  {
    id: 'unbalanced-crossentropy-baseline',
    name: 'Unbalanced Cross-Entropy Logistic Baseline',
    role: 'Benchmark Comparison Baseline',
    balancing: 'None',
    loss: 'Binary Cross-Entropy',
  },
] as const;

/**
 * Binary Focal Loss for imbalanced Network Intrusion Detection.
 * FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
 */
export function focalLoss(
  predictedProb: number,
  target: 0 | 1,
  gamma = 2.0,
  alpha = 0.75
): number {
  const p = Math.min(1 - 1e-7, Math.max(1e-7, predictedProb));
  const pt = target === 1 ? p : 1 - p;
  const alphaT = target === 1 ? alpha : 1 - alpha;
  return -alphaT * Math.pow(1 - pt, gamma) * Math.log(pt);
}

export function focalLossLogitGradient(
  predictedProb: number,
  target: 0 | 1,
  gamma = 2.0,
  alpha = 0.75
): number {
  const p = Math.min(1 - 1e-7, Math.max(1e-7, predictedProb));
  if (target === 1) {
    return alpha * Math.pow(1 - p, gamma) * (gamma * p * Math.log(p) - (1 - p));
  }
  return (1 - alpha) * Math.pow(p, gamma) * (-gamma * (1 - p) * Math.log(1 - p) + p);
}

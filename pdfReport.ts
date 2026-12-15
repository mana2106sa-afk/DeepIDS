import { jsPDF } from 'jspdf';
import autoTable from 'jspdf-autotable';
import type { PipelineSessionSnapshot } from '../types/deepids';

interface DocWithAutoTable extends jsPDF {
  lastAutoTable?: { finalY: number };
}

export function exportEvaluationPdfReport(session: PipelineSessionSnapshot): void {
  const { dataset, preprocess, smoteEnn, training } = session;
  if (!dataset || !preprocess || !smoteEnn || !training) {
    throw new Error('Complete the full DeepIDS pipeline before exporting the PDF report.');
  }

  const doc = new jsPDF({ orientation: 'portrait', unit: 'mm', format: 'a4' }) as DocWithAutoTable;
  const pageWidth = doc.internal.pageSize.getWidth();
  const pageHeight = doc.internal.pageSize.getHeight();
  const margin = 15;
  const contentWidth = pageWidth - margin * 2;

  const cm = training.confusionMatrix;
  const totalTest = Math.max(1, cm.tn + cm.fp + cm.fn + cm.tp);
  const normalSupport = cm.tn + cm.fp;
  const attackSupport = cm.tp + cm.fn;

  // Per-class classification metrics
  const normPrecision = cm.tn + cm.fn > 0 ? (cm.tn / (cm.tn + cm.fn)) * 100 : 0;
  const normRecall = normalSupport > 0 ? (cm.tn / normalSupport) * 100 : 0;
  const normF1 =
    normPrecision + normRecall > 0 ? (2 * normPrecision * normRecall) / (normPrecision + normRecall) : 0;

  const atkPrecision = training.metrics.precision;
  const atkRecall = training.metrics.recall;
  const atkF1 = training.metrics.f1Score;

  const macroPrecision = (normPrecision + atkPrecision) / 2;
  const macroRecall = (normRecall + atkRecall) / 2;
  const macroF1 = (normF1 + atkF1) / 2;

  const weightedPrecision =
    (normPrecision * normalSupport + atkPrecision * attackSupport) / totalTest;
  const weightedRecall = (normRecall * normalSupport + atkRecall * attackSupport) / totalTest;
  const weightedF1 = (normF1 * normalSupport + atkF1 * attackSupport) / totalTest;

  const ensureSpace = (neededMm: number, currentY: number): number => {
    if (currentY + neededMm > pageHeight - 18) {
      doc.addPage();
      return 18;
    }
    return currentY;
  };

  // Header Banner
  doc.setFillColor(15, 23, 42); // Slate 900
  doc.rect(0, 0, pageWidth, 34, 'F');

  doc.setTextColor(255, 255, 255);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(17);
  doc.text('DeepIDS — Evaluation & Classification Report', margin, 14);

  doc.setFont('helvetica', 'normal');
  doc.setFontSize(9.5);
  doc.setTextColor(203, 213, 225); // Slate 300
  doc.text(
    `Dataset: ${dataset.name} (${dataset.rowCount} raw flows)  |  Generated: ${new Date().toLocaleString()}`,
    margin,
    21.5
  );
  doc.text(
    `Model: ${training.architecture}  |  Params: ${training.parameterCount.toLocaleString()}`,
    margin,
    27.5
  );

  let y = 42;

  // Executive KPI Strip (4 boxes)
  const kpiBoxW = (contentWidth - 9) / 4;
  const kpis = [
    { label: 'Accuracy', value: `${training.metrics.accuracy.toFixed(2)}%`, sub: `ROC-AUC ${training.metrics.rocAuc.toFixed(4)}` },
    { label: 'Attack Precision', value: `${training.metrics.precision.toFixed(2)}%`, sub: `PR-AUC ${training.metrics.prAuc.toFixed(4)}` },
    { label: 'Attack Recall', value: `${training.metrics.recall.toFixed(2)}%`, sub: `Baseline ${training.baselineMetrics.recall.toFixed(2)}%` },
    { label: 'F1-Score', value: `${training.metrics.f1Score.toFixed(2)}%`, sub: `FPR ${training.metrics.falsePositiveRate.toFixed(2)}%` },
  ];

  kpis.forEach((kpi, idx) => {
    const x = margin + idx * (kpiBoxW + 3);
    doc.setFillColor(248, 250, 252);
    doc.setDrawColor(226, 232, 240);
    doc.roundedRect(x, y, kpiBoxW, 20, 2, 2, 'FD');

    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8);
    doc.setTextColor(100, 116, 139);
    doc.text(kpi.label, x + 3.5, y + 5.5);

    doc.setFont('helvetica', 'bold');
    doc.setFontSize(13);
    doc.setTextColor(15, 23, 42);
    doc.text(kpi.value, x + 3.5, y + 12.5);

    doc.setFont('helvetica', 'normal');
    doc.setFontSize(7.5);
    doc.setTextColor(71, 85, 105);
    doc.text(kpi.sub, x + 3.5, y + 17.5);
  });

  y += 28;

  // Section 1: Pipeline & Preprocessing Summary
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(11);
  doc.setTextColor(15, 23, 42);
  doc.text('1. Data Preprocessing & SMOTE-ENN Balancing Summary', margin, y);
  y += 3;

  autoTable(doc, {
    startY: y,
    margin: { left: margin, right: margin },
    theme: 'grid',
    headStyles: { fillColor: [241, 245, 249], textColor: [15, 23, 42], fontStyle: 'bold', fontSize: 8.5 },
    bodyStyles: { fontSize: 8.5, textColor: [30, 41, 59] },
    head: [['Pipeline Stage', 'Configuration / Transformation', 'Observed Output']],
    body: [
      [
        'Data Cleaning',
        `Deduplication + ${preprocess.scaler === 'standard' ? 'StandardScaler' : 'MinMaxScaler'}`,
        `${preprocess.cleanedRows} clean rows (${preprocess.duplicatesRemoved} duplicates, ${preprocess.missingImputed} NaN, ${preprocess.infinitiesFixed} Inf fixed)`,
      ],
      [
        'Feature Encoding',
        `${preprocess.encodedCategoricalColumns.length} categorical cols encoded`,
        `${preprocess.featureNames.length} model features · Dropped: ${preprocess.droppedColumns.join(', ') || 'None'}`,
      ],
      [
        'SMOTE-ENN (Train Only)',
        `Train imbalance ${smoteEnn.imbalanceBefore}:1 -> ${smoteEnn.imbalanceAfter}:1`,
        `+${smoteEnn.smoteGenerated} synthetic attacks · -${smoteEnn.ennRemovedNormal + smoteEnn.ennRemovedAttack} ENN noise removed`,
      ],
      [
        'Sequence Tensors',
        `Window T=${training.config.windowSize}, Hidden H=${training.config.hiddenUnits}x2, Batch=${training.config.batchSize}`,
        `Train [${training.sequenceTrainShape.join(', ')}] · Val [${training.sequenceValShape.join(', ')}] · Test [${training.sequenceTestShape.join(', ')}]`,
      ],
      [
        'Focal Loss Objective',
        `Gamma=${training.config.focalGamma}, Alpha=${training.config.focalAlpha}, Epochs=${training.config.epochs}, ValSplit=${Math.round(training.config.validationSplit * 100)}%`,
        `Duration ${training.trainingDurationMs} ms · Decision threshold ${training.testPredictions[0] ? 'calibrated' : '0.50'}`,
      ],
    ],
  });

  y = (doc.lastAutoTable?.finalY ?? y + 40) + 9;

  // Section 2: Classification Report (Per-Class)
  y = ensureSpace(55, y);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(11);
  doc.setTextColor(15, 23, 42);
  doc.text('2. Classification Report (Held-Out Test Split)', margin, y);
  y += 3;

  autoTable(doc, {
    startY: y,
    margin: { left: margin, right: margin },
    theme: 'grid',
    headStyles: { fillColor: [29, 78, 216], textColor: [255, 255, 255], fontStyle: 'bold', fontSize: 8.5 },
    bodyStyles: { fontSize: 8.5, textColor: [30, 41, 59] },
    columnStyles: {
      1: { halign: 'right' },
      2: { halign: 'right' },
      3: { halign: 'right' },
      4: { halign: 'right' },
    },
    head: [['Class / Average', 'Precision', 'Recall', 'F1-Score', 'Support']],
    body: [
      ['NORMAL (0)', `${normPrecision.toFixed(2)}%`, `${normRecall.toFixed(2)}%`, `${normF1.toFixed(2)}%`, `${normalSupport}`],
      ['ATTACK (1)', `${atkPrecision.toFixed(2)}%`, `${atkRecall.toFixed(2)}%`, `${atkF1.toFixed(2)}%`, `${attackSupport}`],
      ['Macro Average', `${macroPrecision.toFixed(2)}%`, `${macroRecall.toFixed(2)}%`, `${macroF1.toFixed(2)}%`, `${totalTest}`],
      ['Weighted Average', `${weightedPrecision.toFixed(2)}%`, `${weightedRecall.toFixed(2)}%`, `${weightedF1.toFixed(2)}%`, `${totalTest}`],
    ],
  });

  y = (doc.lastAutoTable?.finalY ?? y + 40) + 9;

  // Section 3: DeepIDS vs Unbalanced Baseline
  y = ensureSpace(60, y);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(11);
  doc.setTextColor(15, 23, 42);
  doc.text('3. DeepIDS vs. Unbalanced Cross-Entropy Baseline', margin, y);
  y += 3;

  const comparisonRows: Array<[string, number, number, string, boolean?]> = [
    ['Accuracy', training.baselineMetrics.accuracy, training.metrics.accuracy, '%'],
    ['Precision (Attack)', training.baselineMetrics.precision, training.metrics.precision, '%'],
    ['Recall (Rare Attacks)', training.baselineMetrics.recall, training.metrics.recall, '%'],
    ['F1-Score', training.baselineMetrics.f1Score, training.metrics.f1Score, '%'],
    ['False Positive Rate', training.baselineMetrics.falsePositiveRate, training.metrics.falsePositiveRate, '%', true],
    ['Specificity', training.baselineMetrics.specificity, training.metrics.specificity, '%'],
    ['ROC-AUC', training.baselineMetrics.rocAuc, training.metrics.rocAuc, ''],
    ['PR-AUC', training.baselineMetrics.prAuc, training.metrics.prAuc, ''],
  ];

  autoTable(doc, {
    startY: y,
    margin: { left: margin, right: margin },
    theme: 'striped',
    headStyles: { fillColor: [241, 245, 249], textColor: [15, 23, 42], fontStyle: 'bold', fontSize: 8.5 },
    bodyStyles: { fontSize: 8.5, textColor: [30, 41, 59] },
    columnStyles: {
      1: { halign: 'right' },
      2: { halign: 'right', fontStyle: 'bold' },
      3: { halign: 'right' },
    },
    head: [['Metric', 'Baseline (Unbalanced)', 'DeepIDS (BiLSTM+Attn)', 'Delta']],
    body: comparisonRows.map(([name, baseVal, newVal, unit]) => {
      const d = newVal - baseVal;
      const fmt = (v: number) => (unit ? `${v.toFixed(2)}${unit}` : v.toFixed(4));
      return [
        name,
        fmt(baseVal),
        fmt(newVal),
        `${d >= 0 ? '+' : ''}${fmt(d)}`,
      ];
    }),
  });

  y = (doc.lastAutoTable?.finalY ?? y + 50) + 9;

  // Section 4: Confusion Matrix
  y = ensureSpace(46, y);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(11);
  doc.setTextColor(15, 23, 42);
  doc.text('4. Confusion Matrix (Held-Out Test Sequences)', margin, y);
  y += 3;

  autoTable(doc, {
    startY: y,
    margin: { left: margin, right: margin },
    theme: 'grid',
    headStyles: { fillColor: [241, 245, 249], textColor: [15, 23, 42], fontStyle: 'bold', fontSize: 8.5 },
    bodyStyles: { fontSize: 8.5, textColor: [15, 23, 42] },
    columnStyles: {
      1: { halign: 'center' },
      2: { halign: 'center' },
    },
    head: [['Actual \\ Predicted', 'Predicted NORMAL', 'Predicted ATTACK']],
    body: [
      [
        'Actual NORMAL',
        `TN: ${cm.tn} (${((cm.tn / totalTest) * 100).toFixed(1)}%)`,
        `FP: ${cm.fp} (${((cm.fp / totalTest) * 100).toFixed(1)}%)`,
      ],
      [
        'Actual ATTACK',
        `FN: ${cm.fn} (${((cm.fn / totalTest) * 100).toFixed(1)}%)`,
        `TP: ${cm.tp} (${((cm.tp / totalTest) * 100).toFixed(1)}%)`,
      ],
    ],
  });

  y = (doc.lastAutoTable?.finalY ?? y + 32) + 9;

  // Section 5: Vector ROC & PR Curve Plots inside PDF
  y = ensureSpace(58, y);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(11);
  doc.setTextColor(15, 23, 42);
  doc.text('5. ROC & Precision-Recall Curves', margin, y);
  y += 4;

  const plotW = (contentWidth - 8) / 2;
  const plotH = 42;

  const drawCurveBox = (
    boxX: number,
    boxY: number,
    title: string,
    pts: Array<{ x: number; y: number }>,
    drawDiagonal: boolean
  ) => {
    doc.setDrawColor(226, 232, 240);
    doc.setFillColor(248, 250, 252);
    doc.roundedRect(boxX, boxY, plotW, plotH, 2, 2, 'FD');

    doc.setFont('helvetica', 'bold');
    doc.setFontSize(8);
    doc.setTextColor(15, 23, 42);
    doc.text(title, boxX + 4, boxY + 5.5);

    const innerX = boxX + 8;
    const innerY = boxY + 8.5;
    const innerW = plotW - 12;
    const innerH = plotH - 13;

    doc.setDrawColor(203, 213, 225);
    doc.rect(innerX, innerY, innerW, innerH);

    if (drawDiagonal) {
      doc.setDrawColor(148, 163, 184);
      doc.setLineDashPattern([1.5, 1.5], 0);
      doc.line(innerX, innerY + innerH, innerX + innerW, innerY);
      doc.setLineDashPattern([], 0);
    }

    doc.setDrawColor(29, 78, 216);
    doc.setLineWidth(0.7);
    for (let i = 1; i < pts.length; i++) {
      const x1 = innerX + pts[i - 1].x * innerW;
      const y1 = innerY + (1 - pts[i - 1].y) * innerH;
      const x2 = innerX + pts[i].x * innerW;
      const y2 = innerY + (1 - pts[i].y) * innerH;
      doc.line(x1, y1, x2, y2);
    }
    doc.setLineWidth(0.2);
  };

  drawCurveBox(
    margin,
    y,
    `ROC Curve (AUC = ${training.metrics.rocAuc.toFixed(4)})`,
    training.rocCurve,
    true
  );
  drawCurveBox(
    margin + plotW + 8,
    y,
    `Precision-Recall Curve (PR-AUC = ${training.metrics.prAuc.toFixed(4)})`,
    training.prCurve,
    false
  );

  y += plotH + 9;

  // Section 6: Top Feature Salience & Attention Profile
  y = ensureSpace(55, y);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(11);
  doc.setTextColor(15, 23, 42);
  doc.text('6. Top Learned Feature Salience & Epoch Progression', margin, y);
  y += 3;

  const topFeatSlice = training.featureImportance.slice(0, 6);
  autoTable(doc, {
    startY: y,
    margin: { left: margin, right: margin },
    theme: 'grid',
    headStyles: { fillColor: [241, 245, 249], textColor: [15, 23, 42], fontStyle: 'bold', fontSize: 8.5 },
    bodyStyles: { fontSize: 8, textColor: [30, 41, 59] },
    columnStyles: {
      1: { halign: 'right' },
    },
    head: [['Rank & Feature Name', 'Relative Salience (%)']],
    body: topFeatSlice.map((f, i) => [`${i + 1}. ${f.feature}`, `${f.importance.toFixed(1)}%`]),
  });

  y = (doc.lastAutoTable?.finalY ?? y + 36) + 9;

  // Section 7: Sample Test Sequence Predictions
  if (training.testPredictions.length > 0) {
    y = ensureSpace(55, y);
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(11);
    doc.setTextColor(15, 23, 42);
    doc.text('7. Sample Held-Out Test Sequence Predictions', margin, y);
    y += 3;

    autoTable(doc, {
      startY: y,
      margin: { left: margin, right: margin },
      theme: 'striped',
      headStyles: { fillColor: [241, 245, 249], textColor: [15, 23, 42], fontStyle: 'bold', fontSize: 8 },
      bodyStyles: { fontSize: 7.5, textColor: [30, 41, 59] },
      columnStyles: {
        3: { halign: 'right' },
        4: { halign: 'right' },
      },
      head: [['Seq #', 'Actual Subtype', 'Predicted', 'Attack Prob', 'Outcome']],
      body: training.testPredictions.slice(0, 14).map((p) => [
        `#${p.index + 1}`,
        p.subtype,
        p.predictedLabel,
        `${(p.attackProbability * 100).toFixed(2)}%`,
        p.correct ? 'Match' : 'Mismatch',
      ]),
    });

    y = (doc.lastAutoTable?.finalY ?? y + 40) + 8;
  }

  // Conclusion Paragraph
  y = ensureSpace(28, y);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(10.5);
  doc.setTextColor(15, 23, 42);
  doc.text('Executive Summary', margin, y);
  y += 5;

  doc.setFont('helvetica', 'normal');
  doc.setFontSize(8.5);
  doc.setTextColor(51, 65, 85);
  const summaryText =
    `Evaluated on ${dataset.name} (${totalTest} held-out test sequences), DeepIDS combined ` +
    `SMOTE-ENN training-split balancing (${smoteEnn.imbalanceBefore}:1 -> ${smoteEnn.imbalanceAfter}:1) ` +
    `with a Bidirectional LSTM + Bahdanau Attention network optimized via Focal Loss ` +
    `(gamma=${training.config.focalGamma}, alpha=${training.config.focalAlpha}). The system achieved ` +
    `${training.metrics.accuracy.toFixed(2)}% accuracy, ${training.metrics.recall.toFixed(2)}% attack recall, ` +
    `and ${training.metrics.f1Score.toFixed(2)}% F1-score at a ${training.metrics.falsePositiveRate.toFixed(2)}% false positive rate.`;

  const wrappedLines = doc.splitTextToSize(summaryText, contentWidth);
  doc.text(wrappedLines, margin, y);

  // Page numbers footer on every page
  const pageCount = doc.getNumberOfPages();
  for (let p = 1; p <= pageCount; p++) {
    doc.setPage(p);
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8);
    doc.setTextColor(148, 163, 184);
    doc.text(
      `DeepIDS Network Intrusion Detection Report  ·  ${dataset.name}`,
      margin,
      pageHeight - 8
    );
    doc.text(`Page ${p} of ${pageCount}`, pageWidth - margin, pageHeight - 8, {
      align: 'right',
    });
  }

  const safeSlug = dataset.id.replace(/[^a-zA-Z0-9_-]/g, '_');
  doc.save(`deepids_evaluation_report_${safeSlug}.pdf`);
}

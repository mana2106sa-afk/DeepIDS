import type {
  AttackSubtypeCount,
  ColumnProfile,
  DatasetPresetId,
  DatasetSummary,
  RawFlowRecord,
  RawFlowValue,
} from '../src/types/deepids.ts';

interface SeededRng {
  next: () => number;
  normal: (mean?: number, std?: number) => number;
  int: (min: number, max: number) => number;
  pick: <T>(arr: readonly T[]) => T;
}

function createRng(seed: number): SeededRng {
  let state = seed >>> 0;
  const next = (): number => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 4294967296;
  };
  const normal = (mean = 0, std = 1): number => {
    const u1 = Math.max(1e-7, next());
    const u2 = next();
    const z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
    return mean + z * std;
  };
  const int = (min: number, max: number): number =>
    Math.floor(next() * (max - min + 1)) + min;
  const pick = <T>(arr: readonly T[]): T => arr[Math.floor(next() * arr.length)];
  return { next, normal, int, pick };
}

export interface ParsedDatasetBundle {
  summary: DatasetSummary;
  rows: RawFlowRecord[];
}

export const DATASET_PRESET_INFO: Record<
  DatasetPresetId,
  { name: string; fullName: string; description: string; rows: number; features: number }
> = {
  cicids2017: {
    name: 'CICIDS-2017',
    fullName: 'CICIDS-2017 Flow Benchmark (Subset)',
    description:
      'Canadian Institute for Cybersecurity flow features covering BENIGN traffic alongside imbalanced DDoS, PortScan, Botnet, BruteForce, and Infiltration attacks.',
    rows: 960,
    features: 12,
  },
  cicids2018: {
    name: 'CICIDS-2018',
    fullName: 'CSE-CIC-IDS2018 Enterprise Subset',
    description:
      'AWS-scale enterprise network telemetry with benign flows and minority DoS-Hulk, SQL Injection, BruteForce-XSS, and Bot attacks.',
    rows: 960,
    features: 12,
  },
  nslkdd: {
    name: 'NSL-KDD',
    fullName: 'NSL-KDD Intrusion Benchmark',
    description:
      'Classic connection-level benchmark featuring protocol/service/flag attributes and rare U2R, R2L, Probe, and DoS intrusion classes.',
    rows: 900,
    features: 11,
  },
  unsw_nb15: {
    name: 'UNSW-NB15',
    fullName: 'UNSW-NB15 Modern Attack Traffic',
    description:
      'Modern synthetic & real hybrid traffic with Exploits, Fuzzers, Backdoor, Reconnaissance, and Shellcode minority attack patterns.',
    rows: 920,
    features: 12,
  },
};

const NORMAL_LABELS = new Set([
  'normal',
  'benign',
  '0',
  'false',
  'legitimate',
  'ok',
]);

export function isAttackLabel(value: RawFlowValue): boolean {
  if (value === null || value === undefined) return false;
  const normalized = String(value).trim().toLowerCase();
  if (!normalized) return false;
  return !NORMAL_LABELS.has(normalized);
}

function clampMin(v: number, minVal = 0): number {
  return Math.max(minVal, Number(v.toFixed(4)));
}

export function generatePresetDataset(preset: DatasetPresetId): ParsedDatasetBundle {
  const rows: RawFlowRecord[] = [];

  if (preset === 'cicids2017' || preset === 'cicids2018') {
    const rng = createRng(preset === 'cicids2017' ? 201707 : 201802);
    const total = 960;
    const attackTypes =
      preset === 'cicids2017'
        ? [
            { label: 'DDoS', weight: 0.34 },
            { label: 'PortScan', weight: 0.28 },
            { label: 'Botnet', weight: 0.16 },
            { label: 'BruteForce', weight: 0.13 },
            { label: 'Infiltration', weight: 0.09 },
          ]
        : [
            { label: 'DoS-Hulk', weight: 0.35 },
            { label: 'Bot', weight: 0.25 },
            { label: 'BruteForce-Web', weight: 0.18 },
            { label: 'SQL_Injection', weight: 0.12 },
            { label: 'Infiltration', weight: 0.1 },
          ];

    const protocols = ['TCP', 'UDP', 'ICMP'] as const;

    // Generate temporally clustered flow sequences so BiLSTM sequence windows carry genuine signal
    let idx = 0;
    while (idx < total) {
      const isAttackBurst = rng.next() < 0.115; // ~13% attack traffic overall with bursts
      const burstLen = isAttackBurst ? rng.int(4, 9) : rng.int(10, 24);
      const chosenAttack = (() => {
        const r = rng.next();
        let acc = 0;
        for (const t of attackTypes) {
          acc += t.weight;
          if (r <= acc) return t.label;
        }
        return attackTypes[0].label;
      })();

      for (let b = 0; b < burstLen && idx < total; b++, idx++) {
        let flowDuration = clampMin(rng.normal(42000, 18000), 120);
        let fwdPackets = Math.round(clampMin(rng.normal(9, 4), 1));
        let bwdPackets = Math.round(clampMin(rng.normal(8, 4), 0));
        let fwdLenMean = clampMin(rng.normal(185, 65), 20);
        let bwdLenMean = clampMin(rng.normal(310, 120), 0);
        let flowBytesPerSec = clampMin(rng.normal(14500, 6200), 50);
        let flowPktsPerSec = clampMin(rng.normal(48, 22), 1);
        let iatMean = clampMin(rng.normal(4800, 2100), 10);
        let synCount = rng.next() < 0.25 ? 1 : 0;
        let rstCount = rng.next() < 0.08 ? 1 : 0;
        let ackCount = Math.round(clampMin(rng.normal(5, 2), 0));
        let protocol: string = rng.next() < 0.72 ? 'TCP' : rng.next() < 0.9 ? 'UDP' : 'ICMP';
        let label = 'BENIGN';

        if (isAttackBurst) {
          label = chosenAttack;
          if (chosenAttack === 'DDoS' || chosenAttack === 'DoS-Hulk') {
            flowDuration = clampMin(rng.normal(8500, 3200), 40);
            fwdPackets = Math.round(clampMin(rng.normal(42, 14), 8));
            bwdPackets = Math.round(clampMin(rng.normal(2, 1.5), 0));
            fwdLenMean = clampMin(rng.normal(64, 18), 20);
            bwdLenMean = clampMin(rng.normal(42, 20), 0);
            flowBytesPerSec = clampMin(rng.normal(92000, 26000), 5000);
            flowPktsPerSec = clampMin(rng.normal(680, 190), 80);
            iatMean = clampMin(rng.normal(310, 140), 5);
            synCount = rng.next() < 0.88 ? Math.round(clampMin(rng.normal(4, 1.5), 1)) : 1;
            ackCount = Math.round(clampMin(rng.normal(1.2, 0.8), 0));
            protocol = 'TCP';
          } else if (chosenAttack === 'PortScan') {
            flowDuration = clampMin(rng.normal(380, 180), 15);
            fwdPackets = Math.round(clampMin(rng.normal(2, 1), 1));
            bwdPackets = Math.round(clampMin(rng.normal(1, 0.7), 0));
            fwdLenMean = clampMin(rng.normal(44, 10), 20);
            bwdLenMean = clampMin(rng.normal(40, 12), 0);
            flowBytesPerSec = clampMin(rng.normal(68000, 18000), 2000);
            flowPktsPerSec = clampMin(rng.normal(1450, 420), 200);
            iatMean = clampMin(rng.normal(95, 45), 2);
            synCount = 1;
            rstCount = rng.next() < 0.75 ? 1 : 0;
            ackCount = 0;
            protocol = 'TCP';
          } else if (chosenAttack === 'Botnet' || chosenAttack === 'Bot') {
            flowDuration = clampMin(rng.normal(115000, 31000), 10000);
            fwdPackets = Math.round(clampMin(rng.normal(16, 5), 4));
            bwdPackets = Math.round(clampMin(rng.normal(14, 5), 3));
            fwdLenMean = clampMin(rng.normal(98, 22), 30);
            bwdLenMean = clampMin(rng.normal(112, 28), 30);
            flowBytesPerSec = clampMin(rng.normal(3400, 1100), 200);
            flowPktsPerSec = clampMin(rng.normal(14, 5), 2);
            iatMean = clampMin(rng.normal(18500, 4800), 2000);
            synCount = 1;
            ackCount = Math.round(clampMin(rng.normal(11, 3), 2));
            protocol = rng.next() < 0.85 ? 'TCP' : 'UDP';
          } else if (chosenAttack === 'BruteForce' || chosenAttack === 'BruteForce-Web') {
            flowDuration = clampMin(rng.normal(19000, 6200), 800);
            fwdPackets = Math.round(clampMin(rng.normal(22, 6), 6));
            bwdPackets = Math.round(clampMin(rng.normal(18, 5), 4));
            fwdLenMean = clampMin(rng.normal(134, 30), 40);
            bwdLenMean = clampMin(rng.normal(168, 42), 40);
            flowBytesPerSec = clampMin(rng.normal(24500, 7800), 1500);
            flowPktsPerSec = clampMin(rng.normal(185, 55), 30);
            iatMean = clampMin(rng.normal(980, 320), 40);
            synCount = 2;
            rstCount = rng.next() < 0.45 ? 1 : 0;
            ackCount = Math.round(clampMin(rng.normal(14, 4), 4));
            protocol = 'TCP';
          } else {
            // Infiltration / SQL_Injection (subtle rare attacks!)
            flowDuration = clampMin(rng.normal(68000, 18000), 2500);
            fwdPackets = Math.round(clampMin(rng.normal(15, 4), 3));
            bwdPackets = Math.round(clampMin(rng.normal(11, 4), 2));
            fwdLenMean = clampMin(rng.normal(390, 85), 90);
            bwdLenMean = clampMin(rng.normal(460, 110), 80);
            flowBytesPerSec = clampMin(rng.normal(36000, 9500), 3000);
            flowPktsPerSec = clampMin(rng.normal(92, 26), 12);
            iatMean = clampMin(rng.normal(2800, 950), 100);
            synCount = 1;
            rstCount = rng.next() < 0.2 ? 1 : 0;
            ackCount = Math.round(clampMin(rng.normal(9, 3), 2));
            protocol = rng.pick(protocols);
          }
        }

        const record: RawFlowRecord = {
          'Flow ID': `FLW-${100000 + idx}`,
          Protocol: protocol,
          'Flow Duration': flowDuration,
          'Total Fwd Packets': fwdPackets,
          'Total Bwd Packets': bwdPackets,
          'Fwd Packet Length Mean': fwdLenMean,
          'Bwd Packet Length Mean': bwdLenMean,
          'Flow Bytes/s': flowBytesPerSec,
          'Flow Packets/s': flowPktsPerSec,
          'Flow IAT Mean': iatMean,
          'SYN Flag Count': synCount,
          'RST Flag Count': rstCount,
          'ACK Flag Count': ackCount,
          Label: label,
        };

        // Inject realistic raw telemetry artifacts (missing, Infinity, duplicates)
        if (idx % 97 === 14) record['Flow Bytes/s'] = 'Infinity';
        if (idx % 131 === 29) record['Flow IAT Mean'] = null;
        if (idx % 163 === 41) record['Bwd Packet Length Mean'] = null;

        rows.push(record);
      }
    }

    // Add 8 exact duplicate rows to demonstrate deduplication
    for (let d = 0; d < 8; d++) {
      rows.push({ ...rows[d * 40] });
    }

    const info = DATASET_PRESET_INFO[preset];
    return {
      summary: buildDatasetSummary(preset, info.fullName, preset, info.description, rows, 'Label'),
      rows,
    };
  }

  if (preset === 'nslkdd') {
    const rng = createRng(199911);
    const total = 900;
    const services = ['http', 'private', 'domain_u', 'smtp', 'ftp_data', 'ssh'] as const;
    const flags = ['SF', 'S0', 'REJ', 'RSTR', 'SH'] as const;
    const protocols = ['tcp', 'udp', 'icmp'] as const;
    const attacks = [
      { label: 'neptune', weight: 0.36 },
      { label: 'ipsweep', weight: 0.25 },
      { label: 'satan', weight: 0.16 },
      { label: 'guess_passwd', weight: 0.14 },
      { label: 'buffer_overflow', weight: 0.09 },
    ];

    let idx = 0;
    while (idx < total) {
      const isAttack = rng.next() < 0.12;
      const burstLen = isAttack ? rng.int(4, 8) : rng.int(12, 22);
      const r = rng.next();
      let acc = 0;
      let attackLabel = attacks[0].label;
      for (const a of attacks) {
        acc += a.weight;
        if (r <= acc) {
          attackLabel = a.label;
          break;
        }
      }

      for (let b = 0; b < burstLen && idx < total; b++, idx++) {
        let duration = Math.round(clampMin(rng.normal(24, 15), 0));
        let protocol: string = rng.next() < 0.78 ? 'tcp' : rng.next() < 0.92 ? 'udp' : 'icmp';
        let service: string = rng.next() < 0.6 ? 'http' : rng.pick(services);
        let flag: string = rng.next() < 0.84 ? 'SF' : rng.pick(flags);
        let srcBytes = Math.round(clampMin(rng.normal(640, 280), 0));
        let dstBytes = Math.round(clampMin(rng.normal(1950, 820), 0));
        let count = Math.round(clampMin(rng.normal(8, 5), 1));
        let srvCount = Math.round(clampMin(rng.normal(7, 4), 1));
        let serrorRate = clampMin(rng.normal(0.03, 0.03), 0);
        let rerrorRate = clampMin(rng.normal(0.02, 0.02), 0);
        let sameSrvRate = Math.min(1, clampMin(rng.normal(0.91, 0.09), 0.1));
        let label = 'normal';

        if (isAttack) {
          label = attackLabel;
          if (attackLabel === 'neptune') {
            duration = 0;
            protocol = 'tcp';
            service = 'private';
            flag = 'S0';
            srcBytes = 0;
            dstBytes = 0;
            count = Math.round(clampMin(rng.normal(185, 45), 60));
            srvCount = Math.round(clampMin(rng.normal(14, 6), 1));
            serrorRate = Math.min(1, clampMin(rng.normal(0.95, 0.04), 0.7));
            rerrorRate = 0.02;
            sameSrvRate = Math.min(1, clampMin(rng.normal(0.08, 0.05), 0));
          } else if (attackLabel === 'ipsweep' || attackLabel === 'satan') {
            duration = Math.round(clampMin(rng.normal(1, 1), 0));
            protocol = attackLabel === 'ipsweep' ? 'icmp' : 'tcp';
            service = 'private';
            flag = attackLabel === 'ipsweep' ? 'SF' : 'REJ';
            srcBytes = Math.round(clampMin(rng.normal(18, 8), 0));
            dstBytes = 0;
            count = Math.round(clampMin(rng.normal(95, 32), 25));
            srvCount = Math.round(clampMin(rng.normal(3, 2), 1));
            rerrorRate = Math.min(1, clampMin(rng.normal(0.76, 0.14), 0.3));
            sameSrvRate = Math.min(1, clampMin(rng.normal(0.16, 0.08), 0));
          } else {
            // R2L / U2R rare attacks (guess_passwd / buffer_overflow)
            duration = Math.round(clampMin(rng.normal(140, 55), 5));
            protocol = 'tcp';
            service = attackLabel === 'guess_passwd' ? 'ssh' : 'ftp_data';
            flag = rng.next() < 0.6 ? 'RSTR' : 'SF';
            srcBytes = Math.round(clampMin(rng.normal(2450, 750), 200));
            dstBytes = Math.round(clampMin(rng.normal(4100, 1200), 300));
            count = Math.round(clampMin(rng.normal(4, 2), 1));
            srvCount = Math.round(clampMin(rng.normal(3, 1.5), 1));
            serrorRate = clampMin(rng.normal(0.18, 0.08), 0);
            rerrorRate = clampMin(rng.normal(0.32, 0.12), 0);
            sameSrvRate = Math.min(1, clampMin(rng.normal(0.75, 0.15), 0.2));
          }
        }

        const record: RawFlowRecord = {
          duration,
          protocol_type: protocol,
          service,
          flag,
          src_bytes: srcBytes,
          dst_bytes: dstBytes,
          count,
          srv_count: srvCount,
          serror_rate: serrorRate,
          rerror_rate: rerrorRate,
          same_srv_rate: sameSrvRate,
          class: label,
        };

        if (idx % 109 === 12) record.src_bytes = null;
        if (idx % 149 === 33) record.serror_rate = 'NaN';
        rows.push(record);
      }
    }

    for (let d = 0; d < 6; d++) {
      rows.push({ ...rows[d * 50] });
    }

    const info = DATASET_PRESET_INFO.nslkdd;
    return {
      summary: buildDatasetSummary('nslkdd', info.fullName, 'nslkdd', info.description, rows, 'class'),
      rows,
    };
  }

  // UNSW-NB15
  const rng = createRng(201515);
  const total = 920;
  const protos = ['tcp', 'udp', 'unas'] as const;
  const states = ['FIN', 'CON', 'INT', 'REQ', 'RST'] as const;
  const attackCats = [
    { label: 'Exploits', weight: 0.34 },
    { label: 'Fuzzers', weight: 0.26 },
    { label: 'Reconnaissance', weight: 0.2 },
    { label: 'Backdoor', weight: 0.12 },
    { label: 'Shellcode', weight: 0.08 },
  ];

  let idx = 0;
  while (idx < total) {
    const isAttack = rng.next() < 0.13;
    const burstLen = isAttack ? rng.int(4, 8) : rng.int(11, 22);
    const r = rng.next();
    let acc = 0;
    let attackCat = attackCats[0].label;
    for (const c of attackCats) {
      acc += c.weight;
      if (r <= acc) {
        attackCat = c.label;
        break;
      }
    }

    for (let b = 0; b < burstLen && idx < total; b++, idx++) {
      let dur = clampMin(rng.normal(0.45, 0.25), 0.001);
      let proto: string = rng.next() < 0.74 ? 'tcp' : 'udp';
      let state: string = rng.next() < 0.75 ? 'FIN' : 'CON';
      let spkts = Math.round(clampMin(rng.normal(12, 5), 1));
      let dpkts = Math.round(clampMin(rng.normal(14, 6), 0));
      let sbytes = Math.round(clampMin(rng.normal(1100, 420), 40));
      let dbytes = Math.round(clampMin(rng.normal(2400, 950), 0));
      let rate = clampMin(rng.normal(1400, 620), 10);
      let sttl = Math.round(clampMin(rng.normal(31, 4), 1));
      let dttl = Math.round(clampMin(rng.normal(29, 3), 0));
      let sload = clampMin(rng.normal(42000, 15000), 100);
      let label = 'Normal';

      if (isAttack) {
        label = attackCat;
        proto = rng.pick(protos);
        state = attackCat === 'Reconnaissance' ? 'INT' : rng.pick(states);
        if (attackCat === 'Exploits' || attackCat === 'Shellcode') {
          dur = clampMin(rng.normal(1.65, 0.55), 0.05);
          spkts = Math.round(clampMin(rng.normal(28, 9), 4));
          dpkts = Math.round(clampMin(rng.normal(18, 7), 2));
          sbytes = Math.round(clampMin(rng.normal(6800, 2100), 400));
          dbytes = Math.round(clampMin(rng.normal(3200, 1100), 100));
          rate = clampMin(rng.normal(6800, 1800), 400);
          sttl = Math.round(clampMin(rng.normal(254, 4), 64));
          dttl = Math.round(clampMin(rng.normal(252, 5), 60));
          sload = clampMin(rng.normal(185000, 45000), 5000);
        } else {
          dur = clampMin(rng.normal(0.08, 0.04), 0.001);
          spkts = Math.round(clampMin(rng.normal(4, 2), 1));
          dpkts = Math.round(clampMin(rng.normal(2, 1.5), 0));
          sbytes = Math.round(clampMin(rng.normal(320, 110), 46));
          dbytes = Math.round(clampMin(rng.normal(180, 90), 0));
          rate = clampMin(rng.normal(24500, 7200), 1200);
          sttl = Math.round(clampMin(rng.normal(254, 6), 64));
          dttl = Math.round(clampMin(rng.normal(62, 18), 0));
          sload = clampMin(rng.normal(340000, 82000), 10000);
        }
      }

      const record: RawFlowRecord = {
        id: idx + 1,
        dur,
        proto,
        state,
        spkts,
        dpkts,
        sbytes,
        dbytes,
        rate,
        sttl,
        dttl,
        sload,
        attack_cat: label,
      };

      if (idx % 113 === 18) record.sload = 'Infinity';
      if (idx % 141 === 25) record.dbytes = null;
      rows.push(record);
    }
  }

  for (let d = 0; d < 7; d++) {
    rows.push({ ...rows[d * 45] });
  }

  const info = DATASET_PRESET_INFO.unsw_nb15;
  return {
    summary: buildDatasetSummary(
      'unsw_nb15',
      info.fullName,
      'unsw_nb15',
      info.description,
      rows,
      'attack_cat'
    ),
    rows,
  };
}

export function parseCsvText(csvText: string, fileName: string): ParsedDatasetBundle {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  if (lines.length < 10) {
    throw new Error('Uploaded CSV must contain a header row and at least 10 traffic rows.');
  }

  const splitCsvLine = (line: string): string[] => {
    const out: string[] = [];
    let current = '';
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        inQuotes = !inQuotes;
      } else if (ch === ',' && !inQuotes) {
        out.push(current.trim());
        current = '';
      } else {
        current += ch;
      }
    }
    out.push(current.trim());
    return out;
  };

  const headers = splitCsvLine(lines[0]).map((h) => h.replace(/^"|"$/g, '').trim());
  if (headers.length < 3) {
    throw new Error('CSV must include at least 2 feature columns and a target label column.');
  }

  const maxRows = Math.min(lines.length - 1, 5000);
  const rows: RawFlowRecord[] = [];
  for (let i = 1; i <= maxRows; i++) {
    const cells = splitCsvLine(lines[i]);
    if (cells.length !== headers.length) continue;
    const row: RawFlowRecord = {};
    for (let c = 0; c < headers.length; c++) {
      const raw = cells[c].replace(/^"|"$/g, '').trim();
      if (raw === '' || raw.toLowerCase() === 'null' || raw.toLowerCase() === 'na') {
        row[headers[c]] = null;
      } else if (
        raw.toLowerCase() === 'nan' ||
        raw.toLowerCase() === 'inf' ||
        raw.toLowerCase() === 'infinity' ||
        raw.toLowerCase() === '-infinity'
      ) {
        row[headers[c]] = raw;
      } else {
        const num = Number(raw);
        row[headers[c]] = Number.isFinite(num) && raw !== '' ? num : raw;
      }
    }
    rows.push(row);
  }

  if (rows.length < 10) {
    throw new Error('Could not parse enough valid rows from the uploaded CSV.');
  }

  const targetCandidates = ['label', 'class', 'attack_cat', 'target', 'is_attack', 'intrusion'];
  let targetColumn =
    headers.find((h) => targetCandidates.includes(h.toLowerCase())) ?? headers[headers.length - 1];

  return {
    summary: buildDatasetSummary(
      `csv-${Date.now()}`,
      fileName,
      'uploaded_csv',
      `User-uploaded network traffic dataset (${fileName}) parsed for DeepIDS preprocessing and classification.`,
      rows,
      targetColumn
    ),
    rows,
  };
}

function isIdentifierColumnName(name: string): boolean {
  const n = name.toLowerCase().trim();
  return (
    n === 'id' ||
    n === 'flow id' ||
    n === 'flow_id' ||
    n === 'timestamp' ||
    n === 'src ip' ||
    n === 'dst ip' ||
    n === 'srcip' ||
    n === 'dstip'
  );
}

export function buildDatasetSummary(
  id: string,
  name: string,
  source: DatasetPresetId | 'uploaded_csv',
  description: string,
  rows: RawFlowRecord[],
  targetColumn: string
): DatasetSummary {
  const columnNames = rows.length > 0 ? Object.keys(rows[0]) : [];
  let missingCells = 0;
  let infinityCells = 0;

  // Count duplicate rows
  const seen = new Set<string>();
  let duplicateRows = 0;
  for (const r of rows) {
    const sig = JSON.stringify(r);
    if (seen.has(sig)) duplicateRows++;
    else seen.add(sig);
  }

  const columns: ColumnProfile[] = columnNames.map((colName) => {
    let missing = 0;
    let infCount = 0;
    const numericVals: number[] = [];
    const uniqueSet = new Set<string>();
    const samples: string[] = [];

    for (const r of rows) {
      const val = r[colName];
      if (val === null || val === undefined || String(val).trim() === '') {
        missing++;
        continue;
      }
      const str = String(val).trim();
      const lower = str.toLowerCase();
      if (lower === 'infinity' || lower === '-infinity' || lower === 'inf' || lower === 'nan') {
        infCount++;
        continue;
      }
      if (samples.length < 4 && !samples.includes(str)) {
        samples.push(str);
      }
      uniqueSet.add(str);
      const parsed = typeof val === 'number' ? val : Number(str);
      if (Number.isFinite(parsed) && str !== '') {
        numericVals.push(parsed);
      }
    }

    missingCells += missing;
    infinityCells += infCount;

    let type: ColumnProfile['type'] = 'categorical';
    if (colName === targetColumn) {
      type = 'target';
    } else if (isIdentifierColumnName(colName)) {
      type = 'identifier';
    } else if (numericVals.length >= (rows.length - missing - infCount) * 0.85) {
      type = 'numeric';
    }

    let min: number | undefined;
    let max: number | undefined;
    let mean: number | undefined;
    if (type === 'numeric' && numericVals.length > 0) {
      min = Math.min(...numericVals);
      max = Math.max(...numericVals);
      mean = numericVals.reduce((a, b) => a + b, 0) / numericVals.length;
    }

    return {
      name: colName,
      type,
      missingCount: missing,
      infinityCount: infCount,
      uniqueCount: uniqueSet.size,
      min,
      max,
      mean,
      sampleValues: samples,
    };
  });

  // Target breakdown
  const subtypeMap = new Map<string, { count: number; isAttack: boolean }>();
  let normalCount = 0;
  let attackCount = 0;

  for (const r of rows) {
    const rawTarget = r[targetColumn];
    const labelStr = rawTarget === null || rawTarget === undefined ? 'Unknown' : String(rawTarget).trim();
    const attack = isAttackLabel(rawTarget);
    if (attack) attackCount++;
    else normalCount++;

    const prev = subtypeMap.get(labelStr);
    if (prev) prev.count += 1;
    else subtypeMap.set(labelStr, { count: 1, isAttack: attack });
  }

  const attackSubtypes: AttackSubtypeCount[] = Array.from(subtypeMap.entries())
    .map(([labelName, info]) => ({
      name: labelName,
      count: info.count,
      percentage: Number(((info.count / Math.max(1, rows.length)) * 100).toFixed(2)),
      isAttack: info.isAttack,
    }))
    .sort((a, b) => b.count - a.count);

  const imbalanceRatio =
    attackCount > 0 ? Number((normalCount / attackCount).toFixed(2)) : normalCount;

  return {
    id,
    name,
    source,
    description,
    rowCount: rows.length,
    columnCount: columnNames.length,
    targetColumn,
    normalCount,
    attackCount,
    imbalanceRatio,
    missingCells,
    infinityCells,
    duplicateRows,
    columns,
    attackSubtypes,
    previewRows: rows.slice(0, 12),
  };
}

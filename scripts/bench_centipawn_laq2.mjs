// Node 24+: node scripts/bench_centipawn_laq2.mjs '?centipawnCpuct=1.0&centipawnGini=0' > results.json
// Omit the query for shipped settings. Markdown and runtime logs go to stderr.
// Browser: start Vite with TL2_LAQ2_DIR pointing at the bundles, open a fresh
// page with the desired query, then await import('/scripts/bench_centipawn_laq2.mjs').
// Use a fresh page/process per run so the ORT thread settings take effect.
import { parse } from 'valibot';
import { parseFen } from '../src/chess/board.ts';
import { moveToUci } from '../src/chess/moveCodec.ts';
import { CachedEvaluator } from '../src/nn/evaluator.ts';
import * as ort from '../src/nn/ortRuntime.ts';
import { CENTIPAWN_MODELS, centipawnModelIdForUrls, modelMetaUrl, squareformerModelSettings } from '../src/nn/runtimeRegistry.ts';
import { SquareFormerMetaSchema } from '../src/nn/squareFormerMetaSchema.ts';
import { SquareFormerEvaluator } from '../src/nn/squareformerEvaluator.ts';
import { centipawnSearchOptionsForPlay } from '../src/search/centipawn.ts';
import { chooseMove, montyLitePuctPolicy } from '../src/search/puct.ts';
import fixture from '../tests/fixtures/centipawn_s4fix_parity_fixture.json' with { type: 'json' };

const node = typeof document === 'undefined' && globalThis.process?.versions?.node;
const params = new URLSearchParams(node ? process.argv[2] : location.search);
const reference = 's4-armD-A';
const levels = [32, 100];
const batches = [1, 8, 16];

// Full newest-first game histories, including the opening plies of two longer lines.
function position(phase, label, ply) {
  const { fen, history_fens } = fixture.positions.find((p) => p.label === label);
  const line = [fen, ...history_fens].slice(ply == null ? 0 : history_fens.length - ply);
  return { phase, fen: line[0], board: parseFen(line[0]), historyFens: line.slice(1) };
}
const suite = [
  position('opening', 'game 27w ply 26', 6),
  position('opening', 'game 33b ply 18', 9),
  position('middlegame', 'game 27w ply 26'),
  position('middlegame', 'game 39b ply 38'),
  position('tactical', 'game 14b ply 18'),
  position('tactical', 'game 5w ply 37'),
  position('endgame', 'game 30w ply 59'),
  position('endgame', 'game 5w ply 85'),
];

async function load(path) {
  if (node) {
    const fs = process.getBuiltinModule('node:fs/promises');
    const zlib = process.getBuiltinModule('node:zlib');
    const dir = process.env.TL2_LAQ2_DIR ?? '/home/ddbb/data/tiny_leela_runs/campaign_20261028T175023Z/loop_ablation/wave4/laq2_bundles';
    const file = path.startsWith('/laq2-models/') ? dir + '/' + path.split('/').at(-1) : new URL('../public' + path, import.meta.url);
    const bytes = await fs.readFile(file);
    let transferBytes = bytes.length;
    if (path.endsWith('.laq2')) {
      try {
        transferBytes = (await fs.stat(new URL(file.href + '.br'))).size;
      } catch {
        try {
          transferBytes =
            typeof file === 'string'
              ? (await fs.stat(file + '.br')).size
              : zlib.brotliCompressSync(bytes, { params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 11 } }).byteLength;
        } catch {
          transferBytes = zlib.brotliCompressSync(bytes, { params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 11 } }).byteLength;
        }
      }
    }
    return { bytes, transferBytes };
  }
  const response = await fetch(path);
  if (!response.ok) throw new Error(path + ' HTTP ' + response.status);
  const bytes = new Uint8Array(await response.arrayBuffer());
  const brotli = response.headers.get('content-encoding') === 'br';
  if (path.endsWith('.laq2') && (!brotli || !Number(response.headers.get('content-length')))) {
    throw new Error('Expected Brotli with Content-Length for ' + path);
  }
  return { bytes, transferBytes: path.endsWith('.laq2') ? Number(response.headers.get('content-length')) : bytes.length };
}

const sum = (values) => values.reduce((a, b) => a + b, 0);
const percentile = (values, p) => values.toSorted((a, b) => a - b)[Math.ceil(p * values.length) - 1];

async function rawLatency(evaluator, size) {
  const times = [];
  for (let i = -1; i < suite.length; i++) {
    const batch = Array.from({ length: size }, (_, j) => suite[(i + j + suite.length) % suite.length]);
    const boards = batch.map((p) => p.board);
    const contexts = batch.map((p) => ({ historyFens: p.historyFens }));
    const start = performance.now();
    await evaluator.evaluateBatch(boards, contexts);
    if (i >= 0) times.push(performance.now() - start);
  }
  return percentile(times, 0.5);
}

async function search(evaluator, visits) {
  const options = centipawnSearchOptionsForPlay(params, visits);
  const samples = [];
  for (const { board, historyFens } of suite) {
    const sizes = [];
    // As in Play, cache evaluations including full history and legal moves.
    // Start each position cold and count actual post-cache batches (including root).
    const cached = new CachedEvaluator(
      {
        evaluateBatch(boards, contexts) {
          sizes.push(boards.length);
          return evaluator.evaluateBatch(boards, contexts);
        },
      },
      { maxEntries: 4096 },
    );
    const start = performance.now();
    const result = await chooseMove(board, cached, { ...options, historyFens });
    const ms = performance.now() - start;
    samples.push({ move: moveToUci(result.move), value: result.value, ms, completed: result.stats.completedVisits, sizes });
  }
  const times = samples.map((s) => s.ms);
  const sizes = samples.flatMap((s) => s.sizes);
  return {
    p50: percentile(times, 0.5),
    p95: percentile(times, 0.95),
    nps: (1000 * sum(samples.map((s) => s.completed))) / sum(times),
    avgBatch: sum(sizes) / sizes.length,
    batchSize: options.batchSize,
    samples,
  };
}

async function benchmark({ id, path }) {
  const metaPath = modelMetaUrl(path);
  const resolved = centipawnModelIdForUrls(path, metaPath);
  const settings = squareformerModelSettings(resolved);
  if (id !== resolved || !settings.nativeHistory || settings.policyTemperature !== 2) throw new Error('Unexpected model settings for ' + path);
  const meta = parse(SquareFormerMetaSchema, JSON.parse(new TextDecoder().decode((await load(metaPath)).bytes)));
  const { bytes, transferBytes } = await load(path);
  const evaluator = await SquareFormerEvaluator.create(bytes, meta, settings);
  try {
    const unpack = ort.getLastLaq2UnpackStats();
    const diagnostics = await ort.collectOrtRuntimeDiagnostics();
    const session = diagnostics.sessionAttempts.at(-1);
    const rawP50Ms = {};
    for (const size of batches) rawP50Ms[size] = await rawLatency(evaluator, size);
    const play = {};
    for (const visits of levels) play[visits] = await search(evaluator, visits);
    return {
      id,
      path,
      settings,
      transferBytes,
      unpackMs: unpack?.unpackMs ?? 0,
      sessionMs: session.ms,
      providers: session.providers,
      threads: diagnostics.wasm.numThreads,
      rawP50Ms,
      play,
    };
  } finally {
    await evaluator.dispose();
  }
}

function compare(samples, baseline) {
  const centered = (rows) => {
    const mean = sum(rows.map((s) => s.value)) / rows.length;
    return rows.map((s) => s.value - mean);
  };
  const x = centered(samples),
    y = centered(baseline);
  const dot = (a, b) => sum(a.map((v, i) => v * b[i]));
  const norm = Math.sqrt(dot(x, x) * dot(y, y));
  return { matches: samples.filter((s, i) => s.move === baseline[i].move).length, pearson: norm ? dot(x, y) / norm : null };
}

function markdown(models) {
  const rows = [
    ['Model', 'Transfer MiB', 'Unpack ms', 'ORT ms', 'Eval p50 ms 1/8/16', 'Visits', 'Play ms p50/p95', 'NPS', 'Avg batch', 'Matches @100', 'r @100'],
  ];
  for (const m of models) {
    for (const visits of levels) {
      const s = m.play[visits];
      rows.push([
        m.id,
        (m.transferBytes / 2 ** 20).toFixed(2),
        m.unpackMs.toFixed(1),
        m.sessionMs.toFixed(1),
        batches.map((n) => m.rawP50Ms[n].toFixed(2)).join('/'),
        visits,
        s.p50.toFixed(1) + '/' + s.p95.toFixed(1),
        Math.round(s.nps),
        s.avgBatch.toFixed(2) + '/' + s.batchSize,
        visits === 100 ? m.matches + '/' + suite.length : '—',
        visits === 100 ? (m.pearson?.toFixed(3) ?? '—') : '—',
      ]);
    }
  }
  rows.splice(
    1,
    0,
    rows[0].map(() => '---'),
  );
  return rows.map((row) => '| ' + row.join(' | ') + ' |').join('\n');
}

async function run() {
  ort.setRequestedOrtExecutionProviderForCurrentThread('wasm');
  ort.setRequestedOrtWasmThreadsForCurrentThread(1);
  // Pay one-time WASM bootstrap outside all measured session creations.
  const warm = await ort.createOrtSession((await load(CENTIPAWN_MODELS[0].path)).bytes);
  await ort.releaseOrtSession(warm);
  const models = [];
  for (const model of CENTIPAWN_MODELS) models.push(await benchmark(model));
  const baseline = models.find((m) => m.id === reference).play[100].samples;
  for (const model of models) Object.assign(model, compare(model.play[100].samples, baseline));
  const { cpuct, searchPolicy, earlyStop } = centipawnSearchOptionsForPlay(params, 100);
  const report = {
    runtime: node || navigator.userAgent,
    cpuct,
    gini: searchPolicy === montyLitePuctPolicy ? 0.5 : 0,
    earlyStop,
    reference,
    positions: suite.map(({ phase, fen }) => ({ phase, fen })),
    models,
  };
  console.log(JSON.stringify(report, null, 2));
  console.info(markdown(models));
}

if (node) console.info = console.error;
await run();

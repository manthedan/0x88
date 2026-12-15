import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { parseFen } from '../src/chess/board.ts';
import { legalMoves } from '../src/chess/movegen.ts';
import { centipawnAssets } from '../src/lc0/centipawnAssets.ts';
import { createCentipawnEvaluatorCache } from '../src/lc0/centipawnEvaluatorCache.ts';
import { createPlayEngines } from '../src/lc0/play/playEngines.ts';
import { S4FIX_V_EMA_MODEL_ID, squareformerModelSettings } from '../src/nn/runtimeRegistry.ts';
import { centipawnSearchOptions, centipawnSearchOptionsForParams, centipawnSearchOptionsForPlay } from '../src/search/centipawn.ts';
import { montyLitePuctPolicy } from '../src/search/puct.ts';
import { testAnalysisEngines } from './lib/analysis_engines.mjs';

const fixture = JSON.parse(readFileSync(new URL('./fixtures/centipawn_s4fix_search_fixture_n256.json', import.meta.url)));

test('all Centipawn product PUCT paths use the native model constants', async () => {
  const expected = fixture.effective_options.search_options;
  for (const [site, native] of [
    ['cpuct', 'cpuct'],
    ['cpuctBase', 'cpuct_base'],
    ['cpuctFactor', 'cpuct_factor'],
    ['fpu', 'fpu'],
    ['fpuReduction', 'fpu_reduction'],
    ['avWeight', 'av_weight'],
  ])
    assert.ok(Math.abs(centipawnSearchOptions[site] - expected[native]) < 1e-6, site);
  assert.equal(centipawnSearchOptions.cpuctSchedule, expected.cpuct_schedule);
  assert.equal(centipawnSearchOptions.fpuStrategy, expected.fpu_strategy);
  assert.equal(centipawnSearchOptions.searchPolicy, montyLitePuctPolicy);
  assert.equal(squareformerModelSettings(S4FIX_V_EMA_MODEL_ID).policyTemperature, fixture.effective_options.policy_temperature);
  assert.equal(fixture.effective_options.preset, 'monty_lc0both');
  for (const [surface, paths] of [
    ['play', 1],
    ['analysis', 1],
    ['arena', 2],
  ]) {
    const source = readFileSync(new URL(`../src/lc0/${surface}Browser.ts`, import.meta.url), 'utf8');
    assert.equal((source.match(/\.\.\.centipawnSearchOptions/g) ?? []).length, paths, surface);
    if (surface !== 'play') assert.match(source, /centipawnAssets\(params\)/);
  }
  // Play's engine host loads the shipped model on the ORT lane.
  const loads = [];
  const engines = createPlayEngines({
    loadCentipawn: async (spec, options) => {
      loads.push([spec.onnx, spec.meta, options.runtime]);
      throw new Error('loader stops here');
    },
  });
  const ui = { current: () => () => false, mounted: () => true, note() {}, clearNote() {}, progress() {}, hideProgress() {} };
  await assert.rejects(engines.ensureCentipawn(ui), /loader stops here/);
  assert.equal(loads.length, 1);
  assert.match(loads[0][0], /\/models\/s4_cd400k_laqm2_qat_1p5M\.laq2$/);
  assert.match(loads[0][1], /\/models\/s4_cd400k_laqm2_qat_1p5M\.meta\.json$/);
  assert.equal(loads[0][2], 'ort');
});

const arenaCentipawnModel = (_legacyOverride, modelUrl, metaUrl) => centipawnAssets(new URLSearchParams({ centipawnModel: modelUrl, centipawnMeta: metaUrl }));

// Analysis resolves its model in the engine host.
const analysisCentipawnModel = (legacyOverride, modelUrl, metaUrl) =>
  testAnalysisEngines({ centipawn: { legacyOverride, modelUrl, metaUrl, legacyModelUrl: '', legacyMetaUrl: '', manifestUrl: '' } }).centipawnModel();

test('research URL overrides do not inherit the shipped model settings', () => {
  for (const model of [analysisCentipawnModel, arenaCentipawnModel]) {
    const shipped = model(false, '/models/s4fix_v_ema.onnx', '/models/s4fix_v_ema.meta.json');
    assert.equal(shipped.modelId, S4FIX_V_EMA_MODEL_ID);
    const custom = model(false, '/models/other.onnx', '/models/other.meta.json');
    assert.deepEqual(squareformerModelSettings(custom.modelId), { policyTemperature: 1, nativeHistory: false });
  }
});

test('s4fix browser evaluation cache retains older repetition context', async () => {
  const position = fixture.positions.find((position) => position.label === 'game 30w ply 137');
  const history = JSON.parse(readFileSync(new URL('./fixtures/centipawn_s4fix_parity_fixture.json', import.meta.url))).positions.find(
    (p) => p.label === position.label,
  ).history_fens;
  const seen = [];
  const cache = createCentipawnEvaluatorCache(async () => ({
    modelId: S4FIX_V_EMA_MODEL_ID,
    evaluator: {
      evaluate: async (_board, context) => {
        seen.push(context.historyFens.length);
        return { policy: new Map(), wdl: [0, 1, 0] };
      },
    },
  }));
  const evaluator = await cache.get('s4fix', { spec: {}, options: {}, maxEntries: 4, label: 'test' }, () => true);
  await evaluator.evaluate(parseFen(position.fen), { historyFens: history });
  await evaluator.evaluate(parseFen(position.fen), { historyFens: history.slice(0, 16) });
  assert.deepEqual(seen, [137, 16]);
  assert.equal(evaluator.metrics().hits, 0, 'histories with different repetition features cannot alias');
  cache.clear();
});

test('Play and Arena accept the Centipawn retune without changing the native preset', () => {
  for (const query of ['', 'centipawnCpuct=1.5&centipawnGini=0.5', 'centipawnCpuct=NaN&centipawnGini=', 'centipawnCpuct=-1&centipawnGini=-1']) {
    assert.deepEqual(centipawnSearchOptionsForParams(new URLSearchParams(query)), centipawnSearchOptions);
  }
  const params = new URLSearchParams('centipawnCpuct=1.0&centipawnGini=0');
  const tuned = centipawnSearchOptionsForParams(params);
  assert.equal(tuned.cpuct, 1);
  assert.deepEqual(centipawnSearchOptionsForPlay(params, 100), { ...tuned, visits: 100, batchSize: 32, earlyStop: 'root-dominance', includePv: true });
  const board = parseFen(fixture.positions[0].fen);
  const edge = { move: legalMoves(board)[0], prior: 1, visits: 0, virtualVisits: 0 };
  const node = { board, edges: [edge] };
  const context = { ...tuned, cpuctVarianceWeight: 0 };
  // Single-action policy has zero impurity. Native sharp exploration hits its 1.5 cap.
  assert.equal(tuned.searchPolicy.scoreEdge(node, edge, context), 1);
  assert.equal(montyLitePuctPolicy.scoreEdge(node, edge, context), 1.5);
  assert.equal(centipawnSearchOptions.cpuct, 1.5);
  assert.equal(centipawnSearchOptionsForParams(new URLSearchParams('centipawnGini=0')).cpuct, 1.5);
  assert.equal(centipawnSearchOptionsForParams(new URLSearchParams('centipawnCpuct=1')).searchPolicy, montyLitePuctPolicy);
});

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

// The engine host stays page-free so the Svelte route can own the DOM: it
// reaches the page only through its AnalysisEnginePort.
const HOST = new URL('../src/lc0/analysis/analysisEngines.ts', import.meta.url);
const IMPORT = /^\s*(?:import|export)\s(?:[^;]*?\sfrom\s+)?'([^']+)'/gm;

function importGraph(entry) {
  const seen = new Map();
  const visit = (url) => {
    if (seen.has(url.href)) return;
    const text = readFileSync(url, 'utf8');
    const specifiers = [...text.matchAll(IMPORT)].map((match) => match[1]);
    seen.set(url.href, { text, specifiers });
    for (const specifier of specifiers) if (specifier.startsWith('.')) visit(new URL(specifier, url));
  };
  visit(entry);
  return seen;
}

test('the Analysis engine host and its imports load no DOM, chessground or Svelte code', () => {
  const graph = importGraph(HOST);
  assert.ok(graph.size > 10, 'the walk followed the host imports');
  for (const [file, { specifiers }] of graph) {
    for (const specifier of specifiers) {
      assert.doesNotMatch(specifier, /(?:^|\/)browserDom(?:\.ts)?$|^chessground|^svelte|\.svelte$/, `${file} imports ${specifier}`);
    }
  }
  const host = graph.get(HOST.href).text;
  assert.doesNotMatch(host, /\bdocument\b|\bHTMLElement\b/);
});

test('review and retry share reset, full history, depth, single PV and lease release', async () => {
  const { testAnalysisEngines } = await import('./lib/analysis_engines.mjs');
  const { GameTree } = await import('../src/lc0/gameTree.ts');
  const host = testAnalysisEngines();
  const row = { family: 'sf', variant: 'lite', strength: 12 };
  host.syncBrokerParticipants([row]);
  const events = [];
  let fail = false;
  const engine = {
    maxThreads: () => 1,
    setOptions: ({ threads }) => events.push(threads),
    newGame: async () => events.push('reset'),
    analyze: async (fen, { multipv, depth, moves }) => {
      events.push([fen, moves, multipv, depth]);
      if (fail) throw Error('interrupted');
      return [];
    },
  };
  const ask = (game) => host.analyzeReviewPosition({ engine, row, label: 'SF Lite' }, game, game.current, new AbortController().signal);
  const game = new GameTree();
  await ask(game);
  game.addUci('e2e4');
  await ask(game);
  const retry = new GameTree();
  retry.addUci('e2e4');
  fail = true;
  await assert.rejects(ask(retry), /interrupted/);
  fail = false;
  await ask(retry);
  const root = game.root.fen;
  const next = [root, ['e2e4'], 1, 12];
  assert.deepEqual(events, [1, 'reset', [root, [], 1, 12], next, 'reset', next, 'reset', next]);
  assert.equal(host.broker.snapshot().activeLeases.length, 0);
});

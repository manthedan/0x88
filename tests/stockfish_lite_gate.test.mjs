import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { verifyPairFile, verifySearches } from '../scripts/verify_stockfish_lite.mjs';

test('Stockfish gate rejects partial probes and drift even when the best move agrees', () => {
  const row = { id: 'initial', depth: 8, best: 'e2e4', score: 'cp 26', nodes: 113, pv: ['e2e4', 'e7e5'] };
  verifySearches([row], [structuredClone(row)], 1);
  for (const change of [{ id: 'history' }, { depth: 9 }, { best: 'd2d4' }, { score: 'cp 27' }, { nodes: 112 }, { pv: ['e2e4', 'c7c5'] }]) {
    assert.throws(() => verifySearches([row], [{ ...row, ...change }], 1), /initial depth 8/);
  }
  assert.throws(() => verifySearches([row], [], 1), /incomplete/);
  assert.throws(() => verifySearches([], [], 0), /incomplete/);
});

test('missing, duplicate and changed engine artifacts fail before execution', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'pin-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const path = join(dir, 'test.wasm');
  const entry = { path, bytes: 3, sha256: createHash('sha256').update('abc').digest('hex') };
  const verify = (...artifacts) => verifyPairFile({ artifacts }, path);
  writeFileSync(path, 'abc');
  assert.equal(verify(entry).toString(), 'abc');
  assert.throws(() => verify(), /Missing/);
  assert.throws(() => verify(entry, entry), /duplicate/);
  writeFileSync(path, 'def');
  assert.throws(() => verify(entry), /digest/);
});

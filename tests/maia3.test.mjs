import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { parseFen } from '../src/chess/board.ts';
import {
  boardToMaia3Tokens,
  chooseFromMaia3Policy,
  MAIA3_DEFAULT_MODEL_URL,
  maia3InternalsForTests,
  maia3ModelFallbackUrls,
  maia3MoveIndex,
} from '../src/lc0/maia3.ts';

test('Maia3 load order is the graph rewrite, then its QDQ8 source, then upstream fp16, all in the manifest', () => {
  const manifest = JSON.parse(readFileSync('public/models/maia3/manifest.json', 'utf8'));
  const byUrl = new Map(manifest.models.map((entry) => [entry.url, entry]));
  assert.equal(maia3ModelFallbackUrls()[0], MAIA3_DEFAULT_MODEL_URL);
  const chain = maia3ModelFallbackUrls().map((url) => byUrl.get(url));
  assert.ok(chain.every(Boolean), 'every fallback URL has a manifest entry with its sha256');
  // Each fallback is the artifact the previous one was derived from.
  for (let i = 0; i + 1 < chain.length; i++) assert.equal(chain[i].derivedFrom, chain[i + 1].file);
  assert.equal(chain[0].rewritePasses, 'einsum,promo');
  assert.equal(chain.at(-1).derivedFrom, undefined);
  // Distinct URLs and hashes: the model cache keys on the URL and verifies the hash.
  assert.equal(new Set(chain.map((entry) => entry.sha256)).size, chain.length);
});

test('Maia3 move index matches 64x64 plus promotion layout', () => {
  assert.equal(maia3MoveIndex('a1a1'), 0);
  assert.equal(maia3MoveIndex('c2d7'), 691);
  assert.equal(maia3MoveIndex('h8h8'), 4095);
  assert.equal(maia3MoveIndex('a7a8q'), 4096);
  assert.equal(maia3MoveIndex('a7a8n'), 4099);
  assert.equal(maia3MoveIndex('h7h8n'), 4351);
  assert.equal(maia3MoveIndex('a2a1q'), undefined);
});

test('Maia3 tokens normalize black-to-move as white-to-move perspective', () => {
  const white = boardToMaia3Tokens(parseFen('8/8/8/8/8/8/P7/k6K w - - 0 1'));
  // a2 white pawn: square a2 index 8, channel 0.
  assert.equal(white[8 * 12], 1);
  // h1 white king: square h1 index 7, channel 5.
  assert.equal(white[7 * 12 + 5], 1);
  // a1 black king: square a1 index 0, channel 11.
  assert.equal(white[11], 1);

  const black = boardToMaia3Tokens(parseFen('k6K/p7/8/8/8/8/8/8 b - - 0 1'));
  // Original black pawn on a7 mirrors to a2 and becomes the side-to-move white pawn.
  assert.equal(black[8 * 12], 1);
  // Original black king on a8 mirrors to a1 and becomes a white king.
  assert.equal(black[5], 1);
  // Original white king on h8 mirrors to h1 and becomes a black king.
  assert.equal(black[7 * 12 + 11], 1);
});

test('Maia3 legal moves are mirrored back for black to move', () => {
  const board = parseFen('7k/8/8/8/8/8/1p6/4K3 b - - 0 1');
  const moves = maia3InternalsForTests.legalMaia3Moves(board);
  const promo = moves.find((entry) => entry.uci === 'b2b1q');
  assert.ok(promo);
  assert.equal(promo.modelUci, 'b7b8q');
  assert.equal(promo.index, 4132);
});

test('Maia3 legal mask includes castling, en passant, and all promotion pieces', () => {
  const castling = maia3InternalsForTests.legalMaia3Moves(parseFen('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1')).map((entry) => entry.uci);
  assert.ok(castling.includes('e1g1'));
  assert.ok(castling.includes('e1c1'));

  const enPassant = maia3InternalsForTests.legalMaia3Moves(parseFen('rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3')).map((entry) => entry.uci);
  assert.ok(enPassant.includes('e5f6'));

  const whitePromos = maia3InternalsForTests.legalMaia3Moves(parseFen('8/1P5k/8/8/8/8/8/K7 w - - 0 1'));
  assert.deepEqual(
    whitePromos
      .filter((entry) => entry.uci.startsWith('b7b8'))
      .map((entry) => entry.uci)
      .sort(),
    ['b7b8b', 'b7b8n', 'b7b8q', 'b7b8r'],
  );
  assert.deepEqual(
    whitePromos
      .filter((entry) => entry.uci.startsWith('b7b8'))
      .map((entry) => entry.index)
      .sort((a, b) => a - b),
    [4132, 4133, 4134, 4135],
  );
});

test('Maia3 legal mask is empty for terminal no-legal positions', () => {
  assert.equal(maia3InternalsForTests.legalMaia3Moves(parseFen('7k/6Q1/6K1/8/8/8/8/8 b - - 0 1')).length, 0);
  assert.equal(maia3InternalsForTests.legalMaia3Moves(parseFen('7k/5K2/6Q1/8/8/8/8/8 b - - 0 1')).length, 0);
});

test('Maia3 choice helper supports argmax and top-p sampling pool', () => {
  const policy = [
    { uci: 'e2e4', prior: 0.7, logit: 3, index: 796 },
    { uci: 'd2d4', prior: 0.2, logit: 2, index: 731 },
    { uci: 'g1f3', prior: 0.1, logit: 1, index: 405 },
  ];
  assert.equal(chooseFromMaia3Policy(policy, { style: 'argmax' }), 'e2e4');
  for (let i = 0; i < 20; i++) {
    assert.equal(chooseFromMaia3Policy(policy, { style: 'sample', topP: 0.5 }), 'e2e4');
  }
});

test('9c2520b: bad legal policy logits must never turn into a random move or uniform hint', () => {
  const { legalMaia3Moves, legalPolicyFromLogits } = maia3InternalsForTests;
  for (const fen of ['7k/1P6/8/8/8/8/8/7K w - - 0 1', '7k/8/8/8/8/8/1p6/7K b - - 0 1']) {
    const legal = legalMaia3Moves(parseFen(fen));
    for (const temperature of [0.01, 1, 5]) {
      const logits = new Float32Array(4352);
      logits[0] = NaN; // unused outputs may be masked
      const valid = legalPolicyFromLogits(legal, logits, temperature);
      assert.equal(valid.length, legal.length);
      assert.ok(valid.every((m) => m.prior === 1 / legal.length));
      for (const entry of legal) {
        for (const invalid of [NaN, Infinity, -Infinity]) {
          logits[entry.index] = invalid;
          assert.throws(() => legalPolicyFromLogits(legal, logits, temperature), /policy/);
        }
        logits[entry.index] = 0;
      }
      assert.throws(() => legalPolicyFromLogits(legal, logits.subarray(0, 64), temperature), /policy/);
    }
  }
});

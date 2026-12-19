import assert from 'node:assert/strict';
import test from 'node:test';
import { boardToFen, parseFen, squareName } from '../src/chess/board.ts';
import { moveToActionId } from '../src/chess/moveCodec.ts';
import { legalMoves, makeMove } from '../src/chess/movegen.ts';
import { EMSCRIPTEN_MAX_HASH_MB, EmscriptenUciEngine } from '../src/lc0/emscriptenUciEngine.ts';
import { gameOutcome } from '../src/lc0/engineBattle.ts';
import { awaitEngineRetirements, ENGINE_RETIREMENT_CAP_MS, trackEngineRetirement } from '../src/lc0/engineRetirement.ts';
import { MAIA3_POLICY_SIZE, maia3InternalsForTests, maia3ModelFallbackUrls } from '../src/lc0/maia3.ts';
import { BrokeredEvaluator, CachedEvaluator } from '../src/nn/evaluator.ts';
import { searchRoot } from '../src/search/puct.ts';

function* walk() {
  let state = 12345;
  for (let game = 0; game < 4; game++) {
    let board = parseFen();
    for (let ply = 0; ply < 32; ply++) {
      const moves = legalMoves(board);
      if (!moves.length) break;
      yield board;
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      board = makeMove(board, moves[state % moves.length]);
    }
  }
}

test('b7f27b5: impossible double pushes cannot create en passant rights', () => {
  for (const board of walk()) {
    for (const rank of [2, 5])
      for (let file = 0; file < 8; file++) {
        const ep = rank * 8 + file;
        const pawn = board.turn === 'w' ? 'bp' : 'wp';
        const delta = board.turn === 'w' ? -8 : 8;
        const fen = boardToFen(board).split(' ');
        fen[3] = squareName(ep);
        const parsed = parseFen(fen.join(' '));
        if ((rank === 5) !== (board.turn === 'w') || board.squares[ep] || board.squares[ep - delta] || board.squares[ep + delta] !== pawn)
          assert.equal(parsed.epSquare, null, fen.join(' '));
      }
  }
});

test('45f6ba0: a pinned pawn cannot prevent threefold in either color', () => {
  for (const turn of ['w', 'b'])
    for (let file = 0; file < 8; file++)
      for (const side of [-1, 1]) {
        const other = file + side;
        if (other < 0 || other > 7) continue;
        for (const pinned of [true, false]) {
          const board = parseFen('8/8/8/8/8/8/8/8 ' + turn + ' - - 4 5');
          const opponent = turn === 'w' ? 'b' : 'w';
          const home = turn === 'w' ? 0 : 56,
            far = 56 - home,
            row = turn === 'w' ? 32 : 24;
          board.squares[home + file] = turn + 'k';
          board.squares[far + (file < 4 ? 7 : 0)] = opponent + 'k';
          if (pinned) board.squares[far + file] = opponent + 'r';
          board.squares[row + file] = turn + 'p';
          board.squares[row + other] = opponent + 'p';
          const previous = boardToFen(board);
          board.epSquare = row + other + (turn === 'w' ? 8 : -8);
          assert.equal(
            legalMoves(board).some((m) => m.to === board.epSquare),
            !pinned,
          );
          assert.equal(gameOutcome(board, [previous, previous])?.reason, pinned ? 'threefold' : undefined);
        }
      }
});

test('45f6ba0: every legal Maia policy slot rejects nonfinite logits and missing columns', () => {
  const { legalMaia3Moves, legalPolicyFromLogits } = maia3InternalsForTests;
  for (const board of walk()) {
    const moves = legalMaia3Moves(board);
    const logits = new Float32Array(MAIA3_POLICY_SIZE);
    assert.equal(legalPolicyFromLogits(moves, logits, 1).length, legalMoves(board).length);
    assert.throws(() => legalPolicyFromLogits(moves, logits.subarray(1), 1), /invalid move policy/);
    for (const { index } of moves) {
      for (const value of [NaN, Infinity, -Infinity]) {
        logits[index] = value;
        assert.throws(() => legalPolicyFromLogits(moves, logits, 1), /invalid move policy/);
      }
      logits[index] = 0;
    }
  }
});

test('7dd6ebb: constructors and live option changes enforce the same browser Hash limit', () => {
  const create = (hashMb) => new EmscriptenUciEngine({ name: 'test', label: 'test' }, { hashMb }, '/engine.js');
  const engine = create(2);
  for (let mb = 2; mb <= EMSCRIPTEN_MAX_HASH_MB * 2; mb++) {
    if (mb <= EMSCRIPTEN_MAX_HASH_MB) {
      create(mb);
      engine.setOptions({ hashMb: mb });
    } else {
      assert.throws(() => create(mb), RangeError);
      assert.throws(() => engine.setOptions({ hashMb: mb }), RangeError);
    }
  }
});

test('26b8ead: searching a drawn position first cannot change the value of its parent', async () => {
  const evaluator = {
    evaluate(board) {
      const moves = legalMoves(board);
      return { policy: new Map(moves.map((m) => [moveToActionId(m), 1 / moves.length])), wdl: [0.6, 0.3, 0.1] };
    },
    evaluateBatch(boards) {
      return boards.map((b) => this.evaluate(b));
    },
  };
  let count = 0;
  for (const start of walk()) {
    const parent = { ...start, halfmove: 99 };
    const move = legalMoves(parent).find((m) => makeMove(parent, m).halfmove === 100);
    if (!move) continue;
    const child = makeMove(parent, move);
    if (!legalMoves(child).length) continue;
    const tt = new Map();
    const previous = await searchRoot(child, evaluator, { visits: 1, historyFens: [boardToFen(parent)], transpositionTable: tt });
    const options = { visits: 1, batchSize: count % 2 ? 1 : 4, rootMoves: [move] };
    const fresh = await searchRoot(parent, evaluator, options);
    const reused = await searchRoot(parent, evaluator, { ...options, transpositionTable: tt });
    assert.equal(reused.value, fresh.value);
    assert.equal(reused.root.edges[0].child.terminalValue, 0);
    assert.notEqual(reused.root.edges[0].child, previous.root);
    count++;
  }
  assert.ok(count > 80);
});

test('8c97d94: evaluator keys and network inputs use the same history window', async () => {
  const boards = [...walk()].slice(0, 30);
  const fens = boards.map(boardToFen);
  for (let limit = 0; limit < boards.length; limit++) {
    const seen = [];
    const evaluator = new CachedEvaluator(
      {
        evaluateBatch(rows, contexts) {
          seen.push(...contexts);
          return rows.map(() => ({ policy: new Map(), wdl: [1, 0, 0] }));
        },
      },
      { maxHistoryPositions: limit },
    );
    for (const n of [boards.length, limit, limit + 1]) {
      await evaluator.evaluate(boards[0], { historyBoards: boards.slice(0, n), historyFens: fens.slice(0, n) });
    }
    assert.deepEqual(seen, [{ historyBoards: boards.slice(0, limit), historyFens: fens.slice(0, limit) }]);
    assert.equal(evaluator.metrics().hits, 2);
  }
});

test('3ad3379 and e314322: waits cover a snapshot and timeout never fakes native release', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  t.mock.method(console, 'warn', () => {});
  for (let n = 1; n <= 6; n++) {
    const pending = Array.from({ length: n }, () => Promise.withResolvers());
    const real = pending.map((p) => trackEngineRetirement(p.promise));
    let admitted = false,
      finished = false;
    const ready = awaitEngineRetirements().then(() => {
      admitted = true;
    });
    const late = Promise.withResolvers();
    const later = trackEngineRetirement(late.promise);
    const done = Promise.all(real).then(() => {
      finished = true;
    });
    for (const p of pending.slice(1)) p.resolve();
    await new Promise(setImmediate);
    assert.equal(admitted, false);
    if (n % 2) pending[0].resolve();
    else t.mock.timers.tick(ENGINE_RETIREMENT_CAP_MS);
    await new Promise(setImmediate);
    assert.equal(admitted, true);
    assert.equal(finished, Boolean(n % 2));
    pending[0].resolve();
    late.resolve();
    await Promise.all([ready, done, later]);
  }
});

test('2eafa38: broker samples are bounded independently of counters and batch shape', async () => {
  const board = parseFen();
  const broker = new BrokeredEvaluator({ evaluateBatch: (rows) => rows.map(() => ({ policy: new Map(), wdl: [1, 0, 0] })) });
  let requests = 0;
  for (let i = 1; i <= 1050; i++) {
    const n = (i % 3) + 1;
    await Promise.all(Array.from({ length: n }, () => broker.evaluate(board)));
    requests += n;
    if ([1, 512, 1023, 1024, 1025, 1050].includes(i)) {
      const stats = broker.metrics();
      assert.equal(stats.positionsEvaluated, requests);
      assert.equal(stats.waitMs.length, Math.min(1024, requests));
      assert.equal(stats.runMs.length, Math.min(1024, stats.flushes));
      assert.equal(
        Object.values(stats.batchSizes).reduce((a, b) => a + b),
        stats.flushes,
      );
    }
  }
});

test('4a692fe: every Maia fallback follows the current mount without a module reload', (t) => {
  const original = Object.getOwnPropertyDescriptor(globalThis, 'location');
  t.after(() => {
    if (original) Object.defineProperty(globalThis, 'location', original);
    else delete globalThis.location;
  });
  for (const port of [3000, 4000, 3000, 4012, 4000]) {
    const base = 'http://localhost:' + port;
    globalThis.location = new URL('http://localhost:5173/app/play/?assetBase=' + encodeURIComponent(base));
    const urls = maia3ModelFallbackUrls();
    assert.ok(urls.length >= 2);
    for (const url of urls) assert.equal(new URL(url, location).origin, base);
  }
});

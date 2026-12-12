import assert from 'node:assert/strict';
import test from 'node:test';
import { boardToFen, parseFen, START_FEN } from '../src/chess/board.ts';
import { moveToUci } from '../src/chess/moveCodec.ts';
import { legalMoves } from '../src/chess/movegen.ts';
import { describePgnWarning, gameTreeToPgn, parsePgnGame, sanToMove } from '../src/chess/pgn.ts';
import { moveToSan } from '../src/chess/san.ts';
import { analysisRunBroker, analysisRunRowKey, reviewKeySequence } from '../src/lc0/analysisRunSnapshot.ts';
import { reviewRepetitionKey } from '../src/lc0/gameReview.ts';
import { GameTree } from '../src/lc0/gameTree.ts';
import { importLocalPgn, importStoredPgn } from '../src/lc0/localPgnImport.ts';
import { serializeTree } from '../src/lc0/workspaceAutosave.ts';

function* positions() {
  const tree = new GameTree();
  let state = 0x88;
  for (let i = 0; i < 100; i++) {
    yield tree.current.fen;
    const moves = legalMoves(tree.currentBoard());
    if (!moves.length) break;
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    tree.addMove(moves[state % moves.length]);
  }
}

test('e3a7dbd, 0905297, 7b951ac: exported root, branches, annotations and result survive stale headers', () => {
  const results = ['*', '0-1', '1-0', '1/2-1/2'];
  for (const [i, fen] of [...positions()].entries()) {
    const tree = new GameTree(fen);
    tree.root.comment = 'before';
    for (const move of legalMoves(tree.currentBoard()).slice(0, 3)) {
      tree.toStart();
      tree.addMove(move);
      tree.current.comment = 'after';
      tree.current.nags = [1, 14];
      for (const reply of legalMoves(tree.currentBoard()).slice(0, 2)) {
        tree.addMove(reply);
        tree.goTo(tree.current.parent);
      }
    }
    tree.toStart();
    const result = results[i % 4];
    const stale = { FEN: START_FEN, SetUp: '0', Result: results[(i + 1) % 4] };
    const parsed = parsePgnGame(gameTreeToPgn(tree, Object.freeze(stale), result), { strict: true });
    parsed.tree.toStart();
    assert.deepEqual(serializeTree(parsed.tree), serializeTree(tree), fen);
    assert.equal(parsed.result, result);
    assert.equal(parsed.tags.Result, result, fen);
  }
});

test('b6d36e4 and 11c5878: a broken token always ends the line and a comment cannot replace a header', () => {
  const tree = new GameTree();
  const line = ['e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1b5', 'a7a6', 'b5a4', 'g8f6', 'e1g1'];
  for (const uci of line) {
    const prefix = tree
      .lineTo()
      .slice(1)
      .map((n) => n.san);
    for (const token of ['--', 'Z0', '@@@', 'Invalid', 'Qz8']) {
      const pgn = '[White "A"]\n\n{[White "B"]} ' + [...prefix, token, uci, '1-0'].join(' ');
      const parsed = parsePgnGame(pgn);
      assert.equal(parsed.tags.White, 'A');
      assert.equal(parsed.warnings[0].ply, prefix.length + 1);
      assert.deepEqual(
        parsed.tree.mainlineFrom().map((n) => n.san),
        prefix,
      );
      assert.throws(() => parsePgnGame(pgn, { strict: true }));
    }
    tree.addUci(uci);
  }
});

test('8781f19, 467fe87, 547e588: bare pawn pushes never capture and only legal en passant alters review identity', () => {
  for (const fen of [...positions(), '4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 12', 'k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 12']) {
    const board = parseFen(fen);
    const moves = legalMoves(board);
    for (const move of moves) {
      const san = moveToSan(board, move);
      const uci = moveToUci(move);
      assert.equal(moveToUci(sanToMove(board, san)), uci);
      if (/^[a-h]x/.test(san)) {
        const push = sanToMove(board, san.slice(2));
        if (push) assert.equal(push.from % 8, push.to % 8);
      }
    }
    const ep = moves.some((m) => board.epSquare === m.to && board.squares[m.from][1] === 'p' && m.from % 8 !== m.to % 8);
    const stripped = boardToFen({ ...board, epSquare: null });
    assert.equal(reviewRepetitionKey(fen) !== reviewRepetitionKey(stripped), ep, fen);
  }
});

test('f908a55, b16742d, 7da6d90: inserting empty records at any boundary preserves indexed play, annotations and progress', async () => {
  const moves = ['1. e4$1 ; ignore d4\n1... e5 *', '1. d4$2 d5 *'];
  const baseline = await importLocalPgn(moves.join('\n\n'));
  for (const endings of ['\r', '\r\n', '\n'])
    for (const result of ['*', '0-1', '1-0', '1/2-1/2'])
      for (const at of [0, 1, 2]) {
        const chunks = [...moves];
        chunks.splice(at, 0, `[Event "Skipped"]\n[Result "${result}"]\n\n${result} {no moves}`);
        const raw = chunks.join('\n\n').replaceAll('\n', endings);
        for (const load of [importLocalPgn, importStoredPgn]) {
          const progress = [];
          const batch = await load(raw, (done, total) => progress.push([done, total]));
          assert.deepEqual(batch.positionIndex, baseline.positionIndex);
          assert.deepEqual(
            batch.games.map(({ tree }) => tree.root.children[0].nags),
            [[1], [2]],
          );
          assert.equal(batch.skippedGames, 1);
          assert.deepEqual(progress, [
            [0, 3],
            [1, 3],
            [2, 3],
            [3, 3],
          ]);
        }
      }
});

test('2906473 and 8781f19: user-controlled malformed tokens have bounded warnings even inside a variation', () => {
  for (const bad of ['constructor', 'toString', '__proto__', ...[59, 60, 61, 2000, 30000].map((n) => 'Z'.repeat(n))]) {
    for (const pgn of [`1. e4 ${bad} e5 *`, `1. e4 (1. d4 ${bad} d5) e5 *`]) {
      const { warnings } = parsePgnGame(pgn);
      assert.equal(warnings.length, 1);
      const notice = describePgnWarning(warnings[0]);
      assert.ok(notice.length < 200);
      assert.equal(notice.includes('Z'.repeat(60) + '…'), bad.length > 60);
    }
  }
});

test('7efebe6: every ordering of these reversible moves has one final FEN and a distinct history key', () => {
  const row = { family: 'sf', variant: 'lite', strength: 12 };
  const broker = analysisRunBroker([row], { dial: 'eco', cpuBudget: 2 });
  const keys = new Set(),
    fens = new Set();
  const paths = [
    ['b1c3', 'b1a3', 'g1f3', 'g1h3'],
    ['b8c6', 'b8a6', 'g8f6', 'g8h6'],
  ];
  const cycles = paths[0].flatMap((w) => paths[1].map((b) => [w, b, w.slice(2) + w.slice(0, 2), b.slice(2) + b.slice(0, 2)]));
  for (const first of cycles)
    for (const second of cycles) {
      const tree = new GameTree();
      const keyAt = reviewKeySequence(row, broker);
      keyAt(tree.root.fen);
      let key;
      for (const uci of [...first, ...second]) {
        assert.ok(tree.addUci(uci));
        key = keyAt(tree.current.fen);
      }
      const fen = tree.current.fen;
      assert.equal(key, analysisRunRowKey({ fen, positions: tree.historyBoards(), multiPv: 1, runtime: '', servedModels: {}, broker }, row));
      keys.add(key);
      fens.add(fen);
    }
  assert.equal(fens.size, 1);
  assert.equal(keys.size, cycles.length ** 2);
});

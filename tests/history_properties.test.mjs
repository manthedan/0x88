import assert from 'node:assert/strict';
import test from 'node:test';
import { boardToFen, parseFen, START_FEN } from '../src/chess/board.ts';
import { moveToUci } from '../src/chess/moveCodec.ts';
import { legalMoves } from '../src/chess/movegen.ts';
import { gameTreeToPgn, parsePgnGame, sanToMove } from '../src/chess/pgn.ts';
import { moveToSan } from '../src/chess/san.ts';
import { reviewRepetitionKey } from '../src/lc0/gameReview.ts';
import { GameTree } from '../src/lc0/gameTree.ts';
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

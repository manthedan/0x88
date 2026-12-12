import assert from 'node:assert/strict';
import test from 'node:test';
import { moveToUci } from '../src/chess/moveCodec.ts';
import { legalMoves } from '../src/chess/movegen.ts';
import { decodePlayHandoff } from '../src/lc0/analysisHandoff.ts';
import { gameOutcome } from '../src/lc0/engineBattle.ts';
import { reviewRepetitionKey } from '../src/lc0/gameReview.ts';
import { GameTree } from '../src/lc0/gameTree.ts';
import { openingPositionKey } from '../src/lc0/openingNames.ts';
import { positionKey } from '../src/lc0/openingStats.ts';
import { playFromHereUnavailableReason, playPositionFromTree } from '../src/lc0/playPosition.ts';

// 467fe87 and 8c97d94: the app adjudicates legal moves, independently
// of how a particular neural encoder represents the first history entry.
for (const black of [false, true])
  for (const pinned of [false, true]) {
    test(`Play, Arena and Explorer agree after a double push (${black ? 'black' : 'white'} capturer, pinned=${pinned})`, () => {
      const end = black ? 'd3' : 'd6';
      const ranks = black
        ? ['1n2k3', '8', '8', '8', '3Pp3', '8', '8', '1N2' + (pinned ? 'R1K1' : '2K1')]
        : ['1n2' + (pinned ? 'r1k1' : '2k1'), '8', '8', '3pP3', '8', '8', '8', '1N2K3'];
      const start = ranks.join('/') + ' ' + (black ? 'b' : 'w') + ' - ' + end + ' 0 2';
      const tree = new GameTree(start);
      assert.equal(
        legalMoves(tree.currentBoard())
          .map(moveToUci)
          .includes((black ? 'e4' : 'e5') + end),
        !pinned,
      );
      const cycle = black ? ['b8c6', 'b1c3', 'c6b8', 'c3b1'] : ['b1c3', 'b8c6', 'c3b1', 'c6b8'];
      for (let n = 1; n <= 2; n++) {
        for (const move of cycle) assert.ok(tree.addUci(move));
        for (const key of [openingPositionKey, reviewRepetitionKey, positionKey]) assert.equal(key(tree.current.fen) === key(start), pinned);
        const reason = pinned && n === 2 ? 'threefold' : null;
        assert.equal(
          gameOutcome(
            tree.currentBoard(),
            tree
              .lineTo()
              .slice(0, -1)
              .map((node) => node.fen),
          )?.reason ?? null,
          reason,
        );
        assert.equal(playFromHereUnavailableReason(tree), reason ? 'threefold repetition' : null);
        assert.equal(decodePlayHandoff(JSON.stringify({ version: 1, position: playPositionFromTree(tree), at: 5 }), 5).status, reason ? 'invalid' : 'ready');
      }
    });
  }

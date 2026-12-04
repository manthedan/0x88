import assert from 'node:assert/strict';
import { test } from 'node:test';
import { parseFen } from '../src/chess/board.ts';
import { gameOutcome } from '../src/lc0/engineBattle.ts';

const BACK_RANK_MATE = '6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1';
const STALEMATE = '7k/5Q2/6K1/8/8/8/8/8 b - - 0 1';
const KING_VS_KING = '8/8/4k3/8/8/4K3/8/8 w - - 0 1';

test('gameOutcome classifies terminal, draw, and ongoing positions', () => {
  assert.equal(gameOutcome(parseFen(BACK_RANK_MATE)), null, 'mate-in-1 root is still playable');
  assert.deepEqual(gameOutcome(parseFen('rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 0 3')), { result: '0-1', reason: 'checkmate' });
  assert.deepEqual(gameOutcome(parseFen(STALEMATE)), { result: '1/2-1/2', reason: 'stalemate' });
  assert.deepEqual(gameOutcome(parseFen(KING_VS_KING)), { result: '1/2-1/2', reason: 'insufficientMaterial' });
});

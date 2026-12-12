import { type BoardState, boardToFen } from '../chess/board.ts';
import { insufficientMaterial } from '../chess/drawRules.ts';
import { inCheck, legalMoves } from '../chess/movegen.ts';

import { legalPositionKey } from '../chess/positionKey.ts';

export type GameResultCode = '1-0' | '0-1' | '1/2-1/2';

function terminalResult(board: BoardState): { result: GameResultCode; reason: string } | null {
  if (legalMoves(board).length === 0) {
    if (inCheck(board)) {
      return { result: board.turn === 'w' ? '0-1' : '1-0', reason: 'checkmate' };
    }
    return { result: '1/2-1/2', reason: 'stalemate' };
  }
  return null;
}

/**
 * Whether the game is over at this board: checkmate/stalemate or an automatic
 * draw (fifty-move/threefold/insufficient material). Returns null if play
 * continues.
 */
export function gameOutcome(board: BoardState, priorFens: string[] = []): { result: GameResultCode; reason: string } | null {
  const terminal = terminalResult(board);
  if (terminal) return terminal;
  const draw = '1/2-1/2';
  if (board.halfmove >= 100) return { result: draw, reason: 'fiftyMove' };
  // A pinned pawn cannot exercise en passant. Match the book and Play rules,
  // even at a custom game root where neural history keeps the raw EP field.
  if (priorFens.length >= 2) {
    const key = legalPositionKey(boardToFen(board));
    const placement = key.split(' ', 1)[0] + ' ';
    let prior = 0;
    for (const fen of priorFens) {
      if (fen.startsWith(placement) && legalPositionKey(fen) === key && ++prior === 2) return { result: draw, reason: 'threefold' };
    }
  }
  return insufficientMaterial(board) ? { result: draw, reason: 'insufficientMaterial' } : null;
}

import type { BoardState } from '../chess/board.ts';
import { automaticDrawReason } from '../chess/drawRules.ts';
import { inCheck, legalMoves } from '../chess/movegen.ts';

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
  const drawReason = automaticDrawReason(board, priorFens);
  if (drawReason) return { result: '1/2-1/2', reason: drawReason };
  return null;
}

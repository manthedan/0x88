import { parseFen, squareName } from './board.ts';
import { legalMoves } from './movegen.ts';

const homes = { K: [4, 7, 'w'], Q: [4, 0, 'w'], k: [60, 63, 'b'], q: [60, 56, 'b'] } as const;

/** Legal identity for games and opening books. Neural history and search use
 * their own root and pseudo-capture conventions in drawRules.ts. */
export function legalPositionKey(fen: string): string {
  const board = parseFen(fen);
  const { turn, castling, squares, epSquare } = board;
  const rights =
    Object.entries(homes)
      .filter(([right, [king, rook, color]]) => castling.includes(right) && squares[king] === color + 'k' && squares[rook] === color + 'r')
      .map(([r]) => r)
      .join('') || '-';
  // parseFen has already rejected inconsistent double-push targets.
  const ep = epSquare !== null && legalMoves(board).some((move) => move.to === epSquare && squares[move.from] === turn + 'p' && move.from % 8 !== move.to % 8);
  return `${fen.trim().split(/\s+/, 1)[0]} ${turn} ${rights} ${ep ? squareName(epSquare) : '-'}`;
}

import { legalPositionKey as reviewRepetitionKey } from '../chess/positionKey.ts';
/**
 * Pure game-review math: move classification and accuracy from a sequence of
 * white-perspective win probabilities along the mainline, plus an annotated
 * PGN generator. Lichess-style approximations — the per-move accuracy curve
 * is lichess's published formula, the game accuracy is a per-side mean, and
 * Brilliant/Great detection (sacrifice analysis) is intentionally out of
 * scope. See docs/arena_analysis_roadmap.md stage 3.
 */

import { type BoardState, boardToFen, parseFen, START_FEN } from '../chess/board.ts';
import { insufficientMaterial } from '../chess/drawRules.ts';
import { inCheck } from '../chess/movegen.ts';
import { setPgnStartTags } from '../chess/pgn.ts';

export type MoveClass = 'best' | 'good' | 'inaccuracy' | 'mistake' | 'blunder' | 'forced';

export interface ReviewPosition {
  /** White win probability 0..1 for the position before the move. */
  winWhite: number;
  /** Engine best move (UCI) in this position; null when unavailable. */
  bestUci: string | null;
  /** Original White-relative engine scores, retained for portable PGN evals. */
  scoreCp?: number;
  mateIn?: number;
  /** Number of legal moves; 1 marks the played move as forced. */
  legalMoves?: number;
}

export interface ReviewedMove {
  ply: number;
  side: 'w' | 'b';
  san: string;
  uci: string;
  /** White win probability before/after the move. */
  winBefore: number;
  winAfter: number;
  /** Win-probability loss from the mover's perspective, >= 0. */
  moverLoss: number;
  class: MoveClass;
  bestUci: string | null;
  /** Original White-relative score after this move (never inferred from win %). */
  scoreCpAfter?: number;
  mateInAfter?: number;
  /** Lichess-style per-move accuracy 0..100. */
  accuracy: number;
}

export interface GameReview {
  moves: ReviewedMove[];
  /** Per-side accuracy 0..100 (mean of move accuracies; approximate). */
  accuracy: { white: number; black: number };
  counts: { white: Record<MoveClass, number>; black: Record<MoveClass, number> };
  /** Largest mover losses at or above the inaccuracy threshold, descending. */
  criticalMoves: ReviewedMove[];
}

export interface ReviewInputMove {
  san: string;
  uci: string;
}

const INACCURACY = 0.05;
const MISTAKE = 0.1;
const BLUNDER = 0.2;
const BEST_TOLERANCE = 0.005;

export function classifyMoverLoss(moverLoss: number, playedBest: boolean, forced: boolean): MoveClass {
  if (forced) return 'forced';
  if (playedBest || moverLoss <= BEST_TOLERANCE) return 'best';
  if (moverLoss < INACCURACY) return 'good';
  if (moverLoss < MISTAKE) return 'inaccuracy';
  if (moverLoss < BLUNDER) return 'mistake';
  return 'blunder';
}

/** Lichess per-move accuracy from a mover win-probability loss (0..1). */
export function moveAccuracy(moverLoss: number): number {
  const winDiffPercent = Math.max(0, Math.min(1, moverLoss)) * 100;
  const accuracy = 103.1668 * Math.exp(-0.04354 * winDiffPercent) - 3.1669;
  return Math.max(0, Math.min(100, accuracy));
}

function emptyCounts(): Record<MoveClass, number> {
  return { best: 0, good: 0, inaccuracy: 0, mistake: 0, blunder: 0, forced: 0 };
}

/**
 * Review a mainline: `positions` has one entry per position including the
 * final one (positions.length === moves.length + 1); position i is the board
 * the i-th move was played from. The side to move at position 0 is
 * `startTurn` and alternates from there.
 */
export function reviewGame(positions: readonly ReviewPosition[], moves: readonly ReviewInputMove[], startTurn: 'w' | 'b' = 'w'): GameReview {
  if (positions.length !== moves.length + 1) {
    throw new Error(`review needs one position per move plus the final position (got ${positions.length} positions for ${moves.length} moves)`);
  }
  const progress = new GameReviewProgress(moves, startTurn);
  for (const position of positions) progress.add(position);
  return progress.finish();
}

/** Each adjacent pair of scores settles one move. Keep just the five largest
 * losses in order during the search. Only a complete game has an accuracy. */
export class GameReviewProgress {
  private readonly moves: readonly ReviewInputMove[];
  private readonly startTurn: 'w' | 'b';
  private before?: ReviewPosition;
  private readonly reviewed: ReviewedMove[] = [];
  private readonly ranked: ReviewedMove[] = [];

  constructor(moves: readonly ReviewInputMove[], startTurn: 'w' | 'b' = 'w') {
    this.moves = moves;
    this.startTurn = startTurn;
  }

  get criticalMoves(): readonly ReviewedMove[] {
    return this.ranked;
  }

  /** Returns the new key moment only when the displayed list changes. */
  add(position: ReviewPosition): ReviewedMove | undefined {
    if (!Number.isFinite(position.winWhite) || position.winWhite < 0 || position.winWhite > 1) {
      throw new Error('Review requires a finite score for every position.');
    }
    const before = this.before;
    this.before = position;
    if (!before) return;
    const index = this.reviewed.length;
    const move = this.moves[index];
    if (!move) throw new Error('Too many positions for review.');
    const startTurn = this.startTurn;
    const side: 'w' | 'b' = index % 2 === 0 ? startTurn : startTurn === 'w' ? 'b' : 'w';
    const winBefore = before.winWhite;
    const winAfter = position.winWhite;
    const moverLoss = Math.max(0, side === 'w' ? winBefore - winAfter : winAfter - winBefore);
    const playedBest = before.bestUci !== null && before.bestUci === move.uci;
    const forced = before.legalMoves === 1;
    const result: ReviewedMove = {
      ply: index + 1,
      side,
      san: move.san,
      uci: move.uci,
      winBefore,
      winAfter,
      moverLoss,
      class: classifyMoverLoss(moverLoss, playedBest, forced),
      bestUci: before.bestUci,
      ...(position.scoreCp === undefined ? {} : { scoreCpAfter: position.scoreCp }),
      ...(position.mateIn === undefined ? {} : { mateInAfter: position.mateIn }),
      accuracy: moveAccuracy(playedBest || forced ? 0 : moverLoss),
    };

    this.reviewed.push(result);
    if (result.class !== 'inaccuracy' && result.class !== 'mistake' && result.class !== 'blunder') return;
    this.ranked.push(result);
    this.ranked.sort((a, b) => b.moverLoss - a.moverLoss || a.ply - b.ply);
    if (this.ranked.length > 5 && this.ranked.pop() === result) return;
    return result;
  }

  finish(): GameReview {
    if (!this.before || this.reviewed.length !== this.moves.length) throw new Error('Review is incomplete.');
    const reviewed = this.reviewed;
    const counts = { white: emptyCounts(), black: emptyCounts() };
    const accSums = { w: 0, b: 0 };
    const accCounts = { w: 0, b: 0 };
    for (const move of reviewed) {
      counts[move.side === 'w' ? 'white' : 'black'][move.class] += 1;
      // Forced moves carry no information about the player; skip them in accuracy.
      if (move.class === 'forced') continue;
      accSums[move.side] += move.accuracy;
      accCounts[move.side] += 1;
    }
    const accuracy = {
      white: accCounts.w ? Math.round((accSums.w / accCounts.w) * 10) / 10 : 100,
      black: accCounts.b ? Math.round((accSums.b / accCounts.b) * 10) / 10 : 100,
    };
    return { moves: reviewed, accuracy, counts, criticalMoves: this.ranked };
  }
}

/** Plies of inaccuracies, mistakes and blunders, ranked by loss. */
export function criticalReviewPlies(review: GameReview, limit = 5): number[] {
  return review.moves
    .filter((move) => ['inaccuracy', 'mistake', 'blunder'].includes(move.class))
    .sort((a, b) => b.moverLoss - a.moverLoss || a.ply - b.ply)
    .slice(0, Math.max(0, limit))
    .map((move) => move.ply);
}

/** Walk the selected largest swings in game order, wrapping at either end. */
export function adjacentCriticalPly(review: GameReview, current: number, direction: -1 | 1): number | undefined {
  const plies = criticalReviewPlies(review).sort((a, b) => a - b);
  return direction === 1
    ? (plies.find((ply) => ply > current) ?? plies[0])
    : (plies
        .slice()
        .reverse()
        .find((ply) => ply < current) ?? plies.at(-1));
}

export { reviewRepetitionKey };

export function reviewRepetitionCount(board: BoardState, historyFens: string[]): number {
  const key = reviewRepetitionKey(boardToFen(board));
  return 1 + historyFens.filter((fen) => reviewRepetitionKey(fen) === key).length;
}

/**
 * History excludes the current board. Checkmate takes precedence over draw rules.
 * Threefold/50-move draws require a claim: a winning player may decline it, so
 * let the engine score those positions. Only fivefold/75-move draws are automatic.
 */
export function terminalReviewPosition(board: BoardState, historyFens: string[], legalCount: number): ReviewPosition | undefined {
  return terminalReviewAtCount(board, legalCount, reviewRepetitionCount(board, historyFens));
}

/** Count each canonical position once per chronological mainline. */
export function reviewTerminals() {
  const counts = new Map<string, number>();
  return (board: BoardState, legalCount: number) => {
    const key = reviewRepetitionKey(boardToFen(board));
    const count = (counts.get(key) ?? 0) + 1;
    counts.set(key, count);
    return terminalReviewAtCount(board, legalCount, count);
  };
}

function terminalReviewAtCount(board: BoardState, legalCount: number, count: number): ReviewPosition | undefined {
  if (legalCount === 0 && inCheck(board)) {
    return { winWhite: board.turn === 'w' ? 0 : 1, bestUci: null, legalMoves: 0, mateIn: 0 };
  }
  if (legalCount === 0 || insufficientMaterial(board) || board.halfmove >= 150 || count >= 5) {
    return { winWhite: 0.5, bestUci: null, legalMoves: legalCount, scoreCp: 0 };
  }
  return undefined;
}

const CLASS_NAG: Partial<Record<MoveClass, string>> = {
  inaccuracy: '$6',
  mistake: '$2',
  blunder: '$4',
};

export interface AnnotatedPgnOptions {
  tags?: Record<string, string>;
  result?: string;
  startFen?: string;
}

/**
 * Standalone annotated PGN for a reviewed mainline: NAGs for inaccuracies/
 * mistakes/blunders plus portable [%eval] comments only for original engine scores, and the
 * engine best move noted where the played move lost meaningful ground.
 */
export function annotatedPgn(review: GameReview, options: AnnotatedPgnOptions = {}): string {
  const result = ['1-0', '0-1', '1/2-1/2', '*'].includes(options.result ?? '') ? options.result! : '*';
  const startFen = options.startFen ?? START_FEN;
  const tags = { Event: 'Game review', ...options.tags, Result: result };
  setPgnStartTags(tags, startFen);
  const escapeTag = (value: string) =>
    value
      .replace(/\\/g, '\\\\')
      .replace(/"/g, '\\"')
      .replace(/[\r\n]/g, ' ');
  const header = Object.entries(tags)
    .filter(([key]) => /^\w+$/.test(key))
    .map(([key, value]) => `[${key} "${escapeTag(value)}"]`)
    .join('\n');
  const start = parseFen(startFen);
  let fullmove = start.fullmove;
  const tokens: string[] = [];
  review.moves.forEach((move, index) => {
    if (move.side === 'w') tokens.push(`${fullmove}.`);
    else if (index === 0 && start.turn === 'b') tokens.push(`${fullmove}...`);
    tokens.push(move.san);
    const nag = CLASS_NAG[move.class];
    if (nag) tokens.push(nag);
    // A probability-only score is not a centipawn eval. Do not manufacture one.
    const parts: string[] = [];
    if (Number.isFinite(move.mateInAfter)) parts.push(`[%eval #${move.mateInAfter}]`);
    else if (Number.isFinite(move.scoreCpAfter)) parts.push(`[%eval ${(move.scoreCpAfter! / 100).toFixed(2)}]`);
    if (move.bestUci && move.class !== 'best' && move.class !== 'forced' && move.moverLoss >= INACCURACY) {
      parts.push(`best ${move.bestUci}`);
    }
    if (parts.length) tokens.push(`{ ${parts.join(' ')} }`);
    if (move.side === 'b') fullmove += 1;
  });
  tokens.push(result);
  return `${header}\n\n${tokens.join(' ')}\n`;
}

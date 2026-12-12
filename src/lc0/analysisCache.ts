import { type AnalysisLine, evalBarWhitePercent } from './analysisFormat.ts';
import type { EngineRow } from './engineCatalog.ts';
import type { ReviewPosition } from './gameReview.ts';

export function analysisResultCacheKey(fen: string, history: string[], row: EngineRow, settings: { multiPv: number; runtime: string; cpu: string }): string {
  return JSON.stringify([fen, history, row.family, row.variant, row.strength, settings.multiPv, settings.runtime, settings.cpu]);
}

/** Restore a complete selection by exact history/settings, not by FEN alone. */
export function cachedAnalysisSelection(cache: ReadonlyMap<string, AnalysisLine[]>, keys: string[]): AnalysisLine[] | undefined {
  const groups = keys.map((key) => cache.get(key));
  if (groups.some((group) => group === undefined)) return undefined;
  return (groups as AnalysisLine[][]).flat();
}

export function reviewTopLine(lines: AnalysisLine[] | undefined): AnalysisLine | undefined {
  return lines?.find((line) => line.multipv === 1 && !line.error);
}

/** Analysis lines are already White-relative; do not flip Black scores twice. */
export function cachedReviewPosition(lines: AnalysisLine[] | undefined, legalMoves: number): ReviewPosition | undefined {
  const first = reviewTopLine(lines);
  if (!first || (!Number.isFinite(first.scoreCp) && !Number.isFinite(first.mateIn))) return undefined;
  const scoreCp = Number.isFinite(first.scoreCp) ? first.scoreCp : undefined;
  const mateIn = Number.isFinite(first.mateIn) ? first.mateIn : undefined;
  return {
    winWhite: evalBarWhitePercent(scoreCp, mateIn) / 100,
    bestUci: first.pvUci?.[0] ?? null,
    legalMoves,
    ...(Number.isFinite(first.scoreCp) ? { scoreCp: first.scoreCp } : {}),
    ...(Number.isFinite(first.mateIn) ? { mateIn: first.mateIn } : {}),
  };
}

import { parsePgnGame, splitPgnGames } from '../chess/pgn.ts';
import { buildOpeningPositionIndex, type ImportedGame, mergeOpeningMoveStats, type OpeningPositionIndex } from './openingStats.ts';

export const MAX_PGN_BYTES = 1024 * 1024;
export const MAX_PGN_GAMES = 200;
export const MAX_PGN_GAME_BYTES = 32 * 1024;
export const MAX_BACKUP_BYTES = 16 * 1024 * 1024;

export function boundedPgnChunks(raw: string): string[] {
  if (new TextEncoder().encode(raw).length > MAX_PGN_BYTES) throw new Error('PGN batch exceeds 1 MiB. Split it into smaller collections.');
  const chunks = splitPgnGames(raw);
  if (!chunks.length) throw new Error('Paste PGN or choose a .pgn file first.');
  if (chunks.length > MAX_PGN_GAMES) throw new Error('A collection can contain at most 200 games. Split this batch.');
  if (chunks.some((chunk) => new TextEncoder().encode(chunk).length > MAX_PGN_GAME_BYTES))
    throw new Error('One game exceeds 32 KiB. Remove large comments or split the game.');
  return chunks;
}

/** Saved collections predate the new-input batch limits. Replay one game at a time. */
export function storedPgnChunks(raw: string): string[] {
  if (new TextEncoder().encode(raw).length > MAX_BACKUP_BYTES) throw new Error('Collection exceeds 16 MiB.');
  const chunks = splitPgnGames(raw);
  if (!chunks.length) throw new Error('Collection has no PGN games.');
  if (chunks.some((chunk) => new TextEncoder().encode(chunk).length > MAX_PGN_GAME_BYTES))
    throw new Error('One game exceeds 32 KiB. Remove large comments or split the game.');
  return chunks;
}

/** Null means a valid aborted/forfeited record; malformed records must still throw. */
export function parseLocalPgnGame(chunk: string, number: number): ImportedGame | null {
  try {
    const game = parsePgnGame(chunk, { strict: true, mainlineOnly: true });
    if (!game.tree.root.children.length) {
      if (!game.hasResult) throw new Error('No playable moves');
      return null;
    }
    return { tree: game.tree, result: game.result };
  } catch (error) {
    throw new Error(`Game ${number}: ${(error as Error).message}`);
  }
}

export interface LocalPgnBatch {
  games: ImportedGame[];
  skippedGames: number;
  positionIndex: OpeningPositionIndex;
}

/** Yield by elapsed time on interactive imports. Backup replay keeps its per-game yield. */
export async function importLocalPgn(raw: string, onProgress: (done: number, total: number) => void = () => {}, signal?: AbortSignal): Promise<LocalPgnBatch> {
  return importPgnChunks(boundedPgnChunks(raw), onProgress, signal, 8);
}

export async function importStoredPgn(raw: string, onProgress: (done: number, total: number) => void = () => {}, signal?: AbortSignal): Promise<LocalPgnBatch> {
  return importPgnChunks(storedPgnChunks(raw), onProgress, signal);
}

async function importPgnChunks(chunks: string[], onProgress: (done: number, total: number) => void, signal?: AbortSignal, sliceMs = 0): Promise<LocalPgnBatch> {
  const games: ImportedGame[] = [];
  const positionIndex: OpeningPositionIndex = {};
  onProgress(0, chunks.length);
  let deadline = 0;
  for (let i = 0; i < chunks.length; i++) {
    if (performance.now() >= deadline) {
      await new Promise((resolve) => setTimeout(resolve, 0));
      deadline = performance.now() + sliceMs;
    }
    signal?.throwIfAborted();
    const game = parseLocalPgnGame(chunks[i], i + 1);
    if (game) {
      const index = buildOpeningPositionIndex([game]);
      for (const [key, stats] of Object.entries(index)) positionIndex[key] = mergeOpeningMoveStats([positionIndex[key] ?? [], stats]);
      games.push(game);
    }
    onProgress(i + 1, chunks.length);
    signal?.throwIfAborted();
  }
  if (!games.length) throw new Error('No playable moves in this collection.');
  return { games, positionIndex, skippedGames: chunks.length - games.length };
}

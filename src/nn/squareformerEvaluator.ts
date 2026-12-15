import type * as v from 'valibot';
import { type BoardState, boardToFen, type Color, opposite, type PieceRole, parseFen } from '../chess/board.ts';
import { isStmWhiteRankflip, normalizedMoveToOriginal, normalizePositionForStmWhite, rankFlipSquare } from '../chess/boardNormalization.ts';
import { repetitionKey, repetitionKeyFromFen, rootRepetitionKeyFromFen } from '../chess/drawRules.ts';
import { moveToActionId } from '../chess/moveCodec.ts';
import { moveToSquareformerPolicyIndex } from '../chess/moveEncodings.ts';
import { isSquareAttacked, legalMoves } from '../chess/movegen.ts';
import { ExclusiveQueue } from '../lc0/exclusiveQueue.ts';
import { createCentipawnOrtSession } from './centipawnModel.ts';
import type { Evaluation, EvaluationContext, Evaluator } from './evaluator.ts';
import { softmax } from './numerics.ts';
import * as ort from './ortRuntime.ts';
import type { SquareFormerMetaSchema } from './squareFormerMetaSchema.ts';

// Every browser surface wraps this evaluator in a CachedEvaluator whose key
// (FEN + history + legal moves + attack mask) is a superset of this one, so this
// cache only hits when the same position recurs with different legal moves or
// masks. An int64 row is ~12 KB, so keep it small; `?evalInputCacheEntries=0`
// disables it.
const DEFAULT_INPUT_CACHE_ENTRIES = 256;
const REQUESTED_INPUT_CACHE_ENTRIES = Math.floor(
  Number(new URLSearchParams(typeof location === 'undefined' ? '' : location.search).get('evalInputCacheEntries') ?? DEFAULT_INPUT_CACHE_ENTRIES),
);
const INPUT_CACHE_ENTRIES = Number.isFinite(REQUESTED_INPUT_CACHE_ENTRIES)
  ? Math.max(0, Math.min(65536, REQUESTED_INPUT_CACHE_ENTRIES))
  : DEFAULT_INPUT_CACHE_ENTRIES;
type SquareFormerEncodedInput = Float32Array | BigInt64Array | Int32Array;
type CompactIndexDtype = 'int64' | 'int32';
type CompactIndexArray = BigInt64Array | Int32Array;
const PIECES = '.PNBRQKpnbrqk';

function lruGet<K, V>(map: Map<K, V>, key: K): V | undefined {
  const value = map.get(key);
  if (value === undefined) return undefined;
  map.delete(key);
  map.set(key, value);
  return value;
}

function lruPut<K, V>(map: Map<K, V>, key: K, value: V, maxEntries: number): void {
  if (maxEntries <= 0) return;
  if (map.has(key)) map.delete(key);
  map.set(key, value);
  while (map.size > maxEntries) {
    const oldest = map.keys().next().value as K | undefined;
    if (oldest === undefined) break;
    map.delete(oldest);
  }
}

function encodedInputKey(board: BoardState, historyFens: string[], compact: boolean): string {
  return `${compact ? 'c' : 'f'}:${boardToFen(board)}\nh:${historyFens.join('|')}`;
}

export type SquareFormerMeta = v.InferOutput<typeof SquareFormerMetaSchema>;

function pieceId(piece: string | null): number {
  if (!piece) return 0;
  const ch = piece[0] === 'w' ? piece[1].toUpperCase() : piece[1];
  return Math.max(0, PIECES.indexOf(ch));
}

function addBoardFeatures(data: Float32Array, board: BoardState, boardIndex: number, planesPerBoard: number, stride: number) {
  const base = boardIndex * planesPerBoard;
  for (let sq = 0; sq < 64; sq++) data[sq * stride + base + pieceId(board.squares[sq])] = 1;
}

export function squareformerFloatInput(board: BoardState, meta: SquareFormerMeta, historyFens: string[] = []): Float32Array {
  const history = meta.history_plies;
  const planesPerBoard = 13;
  const inputDim = meta.input_dim;
  const data = new Float32Array(64 * inputDim);
  addBoardFeatures(data, board, 0, planesPerBoard, inputDim);
  for (let h = 0; h < history; h++) {
    if (!historyFens[h]) continue;
    addBoardFeatures(data, parseFen(historyFens[h]), h + 1, planesPerBoard, inputDim);
  }
  const base = (history + 1) * planesPerBoard;
  for (let sq = 0; sq < 64; sq++) {
    data[sq * inputDim + base + 0] = board.turn === 'w' ? 1 : 0;
    data[sq * inputDim + base + 1] = board.turn === 'b' ? 1 : 0;
    data[sq * inputDim + base + 2] = board.castling.includes('K') ? 1 : 0;
    data[sq * inputDim + base + 3] = board.castling.includes('Q') ? 1 : 0;
    data[sq * inputDim + base + 4] = board.castling.includes('k') ? 1 : 0;
    data[sq * inputDim + base + 5] = board.castling.includes('q') ? 1 : 0;
    data[sq * inputDim + base + 7] = Math.min(255, board.halfmove) / 100;
  }
  if (board.epSquare !== null) data[board.epSquare * inputDim + base + 6] = 1;
  return data;
}

function castleMask(castling: string): number {
  return (castling.includes('K') ? 1 : 0) | (castling.includes('Q') ? 2 : 0) | (castling.includes('k') ? 4 : 0) | (castling.includes('q') ? 8 : 0);
}

function compactIndexDtype(meta: SquareFormerMeta): CompactIndexDtype {
  return String(meta.input_index_dtype ?? '').toLowerCase() === 'int32' ? 'int32' : 'int64';
}

function compactTensorType(dtype: CompactIndexDtype): 'int64' | 'int32' {
  return dtype === 'int32' ? 'int32' : 'int64';
}

function makeCompactArray(length: number, dtype: CompactIndexDtype): CompactIndexArray {
  return dtype === 'int32' ? new Int32Array(length) : new BigInt64Array(length);
}

function setCompact(data: CompactIndexArray, index: number, value: number) {
  if (data instanceof BigInt64Array) data[index] = BigInt(value);
  else data[index] = value | 0;
}

function addCompactBoard(data: CompactIndexArray, board: BoardState, boardIndex: number, stride: number) {
  for (let sq = 0; sq < 64; sq++) setCompact(data, sq * stride + boardIndex, pieceId(board.squares[sq]));
}

function repetitionKeyCached(board: BoardState): string {
  return boardToFen(board).trim().split(/\s+/).slice(0, 4).join(' ');
}

function compactRepetitionFlags(board: BoardState, historyBoards: Array<BoardState | null>, history: number): number[] {
  const keys: Array<string | null> = [repetitionKeyCached(board)];
  for (let h = 0; h < history; h++) keys.push(historyBoards[h] ? repetitionKeyCached(historyBoards[h]!) : null);
  return keys.map((key, i) => (key == null ? 0 : keys.slice(i + 1).some((older) => older === key) ? 1 : 0));
}

// Native flags scan the whole line with the search's draw-rule keys: earlier
// positions carry only a capturable en-passant square, the FEN root (oldest
// entry) is compared as given.
function nativeRepetitionFlags(board: BoardState, historyBoards: Array<BoardState | null>, historyFens: string[]): number[] {
  return [board, ...historyBoards].map((position, i) => {
    if (!position) return 0;
    const key = repetitionKey(position);
    for (let k = i; k < historyFens.length; k++) {
      const older = k === historyFens.length - 1 ? rootRepetitionKeyFromFen(historyFens[k]) : repetitionKeyFromFen(historyFens[k]);
      if (older === key) return 1;
    }
    return 0;
  });
}

export type SquareFormerSettings = { policyTemperature?: number; nativeHistory?: boolean };

export function squareformerCompactInput(
  board: BoardState,
  meta: SquareFormerMeta,
  historyFens: string[] = [],
  dtype: CompactIndexDtype = compactIndexDtype(meta),
  settings: SquareFormerSettings = {},
): CompactIndexArray {
  const history = meta.history_plies;
  const stride = meta.token_features ?? history + 9;
  const data = makeCompactArray(64 * stride, dtype);
  const historyBoards: Array<BoardState | null> = Array(history).fill(null);
  addCompactBoard(data, board, 0, stride);
  for (let h = 0; h < history; h++) {
    // Native FEN-only midgame inputs repeat the current piece plane, not repetition flags.
    if (!historyFens[h]) {
      if (settings.nativeHistory && !historyFens.length && board.fullmove > 1) addCompactBoard(data, board, h + 1, stride);
      continue;
    }
    const historyBoard = parseFen(historyFens[h]);
    historyBoards[h] = historyBoard;
    addCompactBoard(data, historyBoard, h + 1, stride);
  }
  const base = history + 1;
  const stm = board.turn === 'w' ? 1 : 2;
  const flags = castleMask(board.castling);
  const half = Math.max(0, Math.min(255, Math.trunc(board.halfmove || 0)));
  for (let sq = 0; sq < 64; sq++) {
    setCompact(data, sq * stride + base + 0, stm);
    if (base + 1 < stride) setCompact(data, sq * stride + base + 1, flags);
    if (base + 2 < stride) setCompact(data, sq * stride + base + 2, board.epSquare === sq ? 1 : 0);
    if (base + 3 < stride) setCompact(data, sq * stride + base + 3, half);
    // V2 compact token caches add static square topology tokens after rules.
    if (base + 4 < stride) setCompact(data, sq * stride + base + 4, Math.floor(sq / 8));
    if (base + 5 < stride) setCompact(data, sq * stride + base + 5, sq % 8);
    if (base + 6 < stride) setCompact(data, sq * stride + base + 6, (Math.floor(sq / 8) + (sq % 8)) & 1);
    if (base + 7 < stride) setCompact(data, sq * stride + base + 7, sq);
  }
  if (stride >= history + 9 + history + 1) {
    const repFlags = settings.nativeHistory ? nativeRepetitionFlags(board, historyBoards, historyFens) : compactRepetitionFlags(board, historyBoards, history);
    const repBase = history + 9;
    for (let sq = 0; sq < 64; sq++) {
      for (let i = 0; i < Math.min(history + 1, repFlags.length); i++) setCompact(data, sq * stride + repBase + i, repFlags[i]);
    }
  }
  return data;
}

export const THREATGRAPH_SQUARE_SUMMARY_V1_FEATURES = 28;
export const THREATGRAPH_SQUARE_SUMMARY_V1_FEATURE_NAMES = [
  'stm_attackers_pawn_count',
  'stm_attackers_knight_count',
  'stm_attackers_bishop_count',
  'stm_attackers_rook_count',
  'stm_attackers_queen_count',
  'stm_attackers_king_count',
  'opp_attackers_pawn_count',
  'opp_attackers_knight_count',
  'opp_attackers_bishop_count',
  'opp_attackers_rook_count',
  'opp_attackers_queen_count',
  'opp_attackers_king_count',
  'stm_attackers_total_count',
  'opp_attackers_total_count',
  'stm_min_attacker_value_bucket',
  'opp_min_attacker_value_bucket',
  'occupant_role_type',
  'occupant_color_stm_or_opp',
  'occupant_value_bucket',
  'occupant_attacked_by_enemy',
  'occupant_defended_by_own',
  'occupant_hanging',
  'occupant_pinned_to_king',
  'occupant_value_at_risk_bucket',
  'square_adjacent_to_stm_king',
  'square_adjacent_to_opp_king',
  'chebyshev_distance_to_stm_king_clip8',
  'chebyshev_distance_to_opp_king_clip8',
] as const;
const ROLE_INDEX: Record<PieceRole, number> = { p: 0, n: 1, b: 2, r: 3, q: 4, k: 5 };
const ROLE_TYPE: Record<PieceRole, number> = { p: 1, n: 2, b: 3, r: 4, q: 5, k: 6 };
const ROLE_VALUE_BUCKET: Record<PieceRole, number> = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 20 };
const KNIGHT_DELTAS = [
  [1, 2],
  [2, 1],
  [-1, 2],
  [-2, 1],
  [1, -2],
  [2, -1],
  [-1, -2],
  [-2, -1],
] as const;
const KING_DELTAS = [
  [1, 1],
  [1, 0],
  [1, -1],
  [0, 1],
  [0, -1],
  [-1, 1],
  [-1, 0],
  [-1, -1],
] as const;
const BISHOP_DELTAS = [
  [1, 1],
  [1, -1],
  [-1, 1],
  [-1, -1],
] as const;
const ROOK_DELTAS = [
  [1, 0],
  [-1, 0],
  [0, 1],
  [0, -1],
] as const;

type AttackAccumulator = {
  byRole: Uint8Array;
  total: Uint8Array;
  minValue: Uint8Array;
};

const fileOf = (sq: number) => sq & 7;
const rankOf = (sq: number) => sq >> 3;
const onBoard = (file: number, rank: number) => file >= 0 && file < 8 && rank >= 0 && rank < 8;
const sqIndex = (file: number, rank: number) => file + rank * 8;
const colorIndex = (color: Color) => (color === 'w' ? 0 : 1);
const roleOf = (piece: string): PieceRole => piece[1] as PieceRole;
const chebyshev = (a: number, b: number) => Math.max(Math.abs(fileOf(a) - fileOf(b)), Math.abs(rankOf(a) - rankOf(b)));

function kingSquareLocal(board: BoardState, color: Color): number | null {
  const target = `${color}k`;
  const sq = board.squares.findIndex((piece) => piece === target);
  return sq >= 0 ? sq : null;
}

function markAttack(acc: AttackAccumulator, color: Color, role: PieceRole, sq: number): void {
  const c = colorIndex(color);
  const r = ROLE_INDEX[role];
  const roleIndex = (c * 64 + sq) * 6 + r;
  acc.byRole[roleIndex] = Math.min(8, acc.byRole[roleIndex] + 1);
  const idx = c * 64 + sq;
  acc.total[idx] = Math.min(8, acc.total[idx] + 1);
  const v = ROLE_VALUE_BUCKET[role];
  if (acc.minValue[idx] === 0 || v < acc.minValue[idx]) acc.minValue[idx] = v;
}

function addSliderAttacks(
  board: BoardState,
  acc: AttackAccumulator,
  from: number,
  color: Color,
  role: PieceRole,
  dirs: readonly (readonly [number, number])[],
): void {
  for (const [df, dr] of dirs) {
    let f = fileOf(from) + df;
    let r = rankOf(from) + dr;
    while (onBoard(f, r)) {
      const sq = sqIndex(f, r);
      markAttack(acc, color, role, sq);
      if (board.squares[sq]) break;
      f += df;
      r += dr;
    }
  }
}

function threatgraphAttackAccumulator(board: BoardState): AttackAccumulator {
  const acc = {
    byRole: new Uint8Array(2 * 64 * 6),
    total: new Uint8Array(2 * 64),
    minValue: new Uint8Array(2 * 64),
  };
  for (let from = 0; from < 64; from++) {
    const piece = board.squares[from];
    if (!piece) continue;
    const color = piece[0] as Color;
    const role = roleOf(piece);
    const f0 = fileOf(from);
    const r0 = rankOf(from);
    if (role === 'p') {
      const dr = color === 'w' ? 1 : -1;
      for (const df of [-1, 1]) {
        const f = f0 + df;
        const r = r0 + dr;
        if (onBoard(f, r)) markAttack(acc, color, role, sqIndex(f, r));
      }
    } else if (role === 'n') {
      for (const [df, dr] of KNIGHT_DELTAS) {
        const f = f0 + df;
        const r = r0 + dr;
        if (onBoard(f, r)) markAttack(acc, color, role, sqIndex(f, r));
      }
    } else if (role === 'k') {
      for (const [df, dr] of KING_DELTAS) {
        const f = f0 + df;
        const r = r0 + dr;
        if (onBoard(f, r)) markAttack(acc, color, role, sqIndex(f, r));
      }
    } else if (role === 'b') addSliderAttacks(board, acc, from, color, role, BISHOP_DELTAS);
    else if (role === 'r') addSliderAttacks(board, acc, from, color, role, ROOK_DELTAS);
    else if (role === 'q') {
      addSliderAttacks(board, acc, from, color, role, BISHOP_DELTAS);
      addSliderAttacks(board, acc, from, color, role, ROOK_DELTAS);
    }
  }
  return acc;
}

function isPinnedToKingLocal(board: BoardState, color: Color, sq: number): boolean {
  const piece = board.squares[sq];
  if (!piece || piece[0] !== color || piece[1] === 'k') return false;
  const king = kingSquareLocal(board, color);
  if (king === null) return false;
  const without: BoardState = { ...board, squares: [...board.squares] };
  without.squares[sq] = null;
  return isSquareAttacked(without, king, opposite(color));
}

export function threatgraphSquareSummaryV1(board: BoardState, rankflipColorSwap = false): Float32Array {
  const fdim = THREATGRAPH_SQUARE_SUMMARY_V1_FEATURES;
  const acc = threatgraphAttackAccumulator(board);
  const out = new Float32Array(64 * fdim);
  const stm = board.turn;
  const opp = opposite(stm);
  const stmIndex = colorIndex(stm);
  const oppIndex = colorIndex(opp);
  const stmKing = kingSquareLocal(board, stm);
  const oppKing = kingSquareLocal(board, opp);
  for (let outSq = 0; outSq < 64; outSq++) {
    const sq = rankflipColorSwap ? rankFlipSquare(outSq) : outSq;
    const base = outSq * fdim;
    for (let i = 0; i < 6; i++) {
      out[base + i] = acc.byRole[(stmIndex * 64 + sq) * 6 + i];
      out[base + 6 + i] = acc.byRole[(oppIndex * 64 + sq) * 6 + i];
    }
    const stmAttackers = acc.total[stmIndex * 64 + sq];
    const oppAttackers = acc.total[oppIndex * 64 + sq];
    out[base + 12] = stmAttackers;
    out[base + 13] = oppAttackers;
    out[base + 14] = acc.minValue[stmIndex * 64 + sq];
    out[base + 15] = acc.minValue[oppIndex * 64 + sq];
    const piece = board.squares[sq];
    if (piece) {
      const color = piece[0] as Color;
      const role = roleOf(piece);
      const enemy = opposite(color);
      const ownIndex = colorIndex(color);
      const enemyIndex = colorIndex(enemy);
      const ownAttackers = acc.total[ownIndex * 64 + sq];
      const enemyAttackers = acc.total[enemyIndex * 64 + sq];
      const minEnemy = acc.minValue[enemyIndex * 64 + sq];
      const pieceValue = ROLE_VALUE_BUCKET[role];
      out[base + 16] = ROLE_TYPE[role];
      out[base + 17] = color === stm ? 1 : 2;
      out[base + 18] = pieceValue;
      out[base + 19] = enemyAttackers > 0 ? 1 : 0;
      out[base + 20] = ownAttackers > 0 ? 1 : 0;
      out[base + 21] = enemyAttackers > 0 && ownAttackers === 0 ? 1 : 0;
      out[base + 22] = isPinnedToKingLocal(board, color, sq) ? 1 : 0;
      out[base + 23] = role !== 'k' && enemyAttackers > 0 && (ownAttackers === 0 || (minEnemy > 0 && minEnemy <= pieceValue)) ? pieceValue : 0;
    }
    out[base + 24] = stmKing !== null && chebyshev(stmKing, sq) <= 1 ? 1 : 0;
    out[base + 25] = oppKing !== null && chebyshev(oppKing, sq) <= 1 ? 1 : 0;
    out[base + 26] = stmKing === null ? 8 : Math.min(8, chebyshev(stmKing, sq));
    out[base + 27] = oppKing === null ? 8 : Math.min(8, chebyshev(oppKing, sq));
  }
  return out;
}

export function isCompactMeta(meta: SquareFormerMeta): boolean {
  return meta.input_mode === 'embedding' || meta.input_format === 'compact_uint8_embeddings' || meta.input_format === 'compact_uint8_tokens';
}

function outputNames(outputs: Record<string, ort.Tensor>): string {
  return Object.keys(outputs).sort().join(', ') || '<none>';
}

function requiredFloatOutput(outputs: Record<string, ort.Tensor>, name: string): Float32Array {
  const tensor = outputs[name];
  if (!tensor) throw new Error(`SquareFormer ONNX output missing required tensor '${name}'. Available outputs: ${outputNames(outputs)}`);
  if (!(tensor.data instanceof Float32Array))
    throw new Error(`SquareFormer ONNX output '${name}' expected float32 data, got ${Object.prototype.toString.call(tensor.data)}`);
  return tensor.data;
}

function optionalFloatOutput(outputs: Record<string, ort.Tensor>, name: string): Float32Array | undefined {
  const tensor = outputs[name];
  if (!tensor) return undefined;
  if (!(tensor.data instanceof Float32Array))
    throw new Error(`SquareFormer ONNX output '${name}' expected float32 data, got ${Object.prototype.toString.call(tensor.data)}`);
  return tensor.data;
}

const SQUAREFORMER_USED_OUTPUTS = ['policy', 'wdl', 'wdl_sf18', 'action_values', 'rank_scores', 'regrets'] as const;

function selectedSquareformerOutputs(session: ort.InferenceSession): string[] | undefined {
  const names = (session as unknown as { outputNames?: string[] }).outputNames;
  if (!Array.isArray(names)) return undefined;
  const fetches = SQUAREFORMER_USED_OUTPUTS.filter((name) => names.includes(name));
  return fetches.length ? fetches : undefined;
}

export class SquareFormerEvaluator implements Evaluator {
  private session: ort.InferenceSession;
  private meta: SquareFormerMeta;
  private inputCache = new Map<string, SquareFormerEncodedInput>();
  private destroyed = false;
  private disposal: Promise<void> | null = null;
  // ORT-web does not guard a session against overlapping run() calls or a
  // release() while a run is suspended (WebGPU/asyncify), so runs are queued
  // and destroy() releases the session only after the queue drains.
  private readonly queue = new ExclusiveQueue();
  private settings: SquareFormerSettings;
  constructor(session: ort.InferenceSession, meta: SquareFormerMeta, settings: SquareFormerSettings = {}) {
    this.session = session;
    this.meta = meta;
    this.settings = settings;
  }
  static async create(
    modelPath: string | Uint8Array | ArrayBuffer,
    meta: SquareFormerMeta,
    settings: SquareFormerSettings = {},
    options: ort.CreateOrtSessionOptions & { verifiedCentipawn?: boolean } = {},
  ): Promise<SquareFormerEvaluator> {
    const session =
      options.verifiedCentipawn && typeof modelPath === 'string'
        ? await createCentipawnOrtSession(modelPath, undefined, options.signal, options.onLaq2Unpack ? { onLaq2Unpack: options.onLaq2Unpack } : undefined)
        : await ort.createOrtSession(modelPath, options);
    return new SquareFormerEvaluator(session, meta, settings);
  }
  async evaluate(board: BoardState, context: EvaluationContext = {}): Promise<Evaluation> {
    return (await this.evaluateBatch([board], [context]))[0];
  }

  private cachedEncodedInput(board: BoardState, historyFens: string[], compact: boolean): SquareFormerEncodedInput {
    const key = encodedInputKey(board, historyFens, compact);
    const cached = lruGet(this.inputCache, key);
    if (cached) return cached;
    const encoded = compact
      ? squareformerCompactInput(board, this.meta, historyFens, compactIndexDtype(this.meta), this.settings)
      : squareformerFloatInput(board, this.meta, historyFens);
    lruPut(this.inputCache, key, encoded, INPUT_CACHE_ENTRIES);
    return encoded;
  }

  async evaluateBatch(boards: BoardState[], contexts: EvaluationContext[] = []): Promise<Evaluation[]> {
    if (this.destroyed) throw new Error('SquareFormer evaluator is destroyed');
    if (!boards.length) return [];
    const t0 = ort.tinyLeelaNowMs();
    if (boards.length > 1 && this.meta.onnx_dynamic_batch !== true) {
      const out: Evaluation[] = [];
      for (let i = 0; i < boards.length; i++) out.push((await this.evaluateBatch([boards[i]], [contexts[i] ?? {}]))[0]);
      ort.tinyLeelaLogLatency('squareformer.evaluateBatch.static-loop', { batch: boards.length, totalMs: ort.tinyLeelaNowMs() - t0 });
      return out;
    }
    const normalized = boards.map((board, i) => {
      const context = contexts[i] ?? {};
      const n = isStmWhiteRankflip(this.meta.board_normalization)
        ? normalizePositionForStmWhite(board, context.historyFens ?? [], context.legalMoves)
        : { board, historyFens: context.historyFens ?? [], legalMoves: context.legalMoves, flipped: false };
      return { ...n, attackSummaryChannelMask: context.attackSummaryChannelMask };
    });
    const tNormalized = ort.tinyLeelaNowMs();
    const evalBoards = normalized.map((n) => n.board);
    const evalContexts = normalized.map((n) => ({ historyFens: n.historyFens, legalMoves: n.legalMoves }));
    const compact = isCompactMeta(this.meta);
    const indexDtype = compactIndexDtype(this.meta);
    const stride = compact ? (this.meta.token_features ?? this.meta.history_plies + 9) : this.meta.input_dim;
    const one = 64 * stride;
    const input = compact ? makeCompactArray(boards.length * one, indexDtype) : new Float32Array(boards.length * one);
    for (let i = 0; i < boards.length; i++) {
      const row = this.cachedEncodedInput(evalBoards[i], evalContexts[i]?.historyFens ?? [], compact);
      (input as BigInt64Array | Int32Array | Float32Array).set(row as never, i * one);
    }
    const tEncoded = ort.tinyLeelaNowMs();
    const shape: [number, number, number] = [boards.length, 64, stride];
    const feeds: Record<string, ort.Tensor> = {
      tokens: compact
        ? new ort.Tensor(compactTensorType(indexDtype), input as CompactIndexArray, shape)
        : new ort.Tensor('float32', input as Float32Array, shape),
    };
    const attackFeatures = Number(this.meta.attack_summary_feature_count ?? 0);
    if (attackFeatures > 0) {
      if (this.meta.attack_summary_schema !== 'threatgraph_square_summary_v1' || attackFeatures !== THREATGRAPH_SQUARE_SUMMARY_V1_FEATURES) {
        throw new Error(`Unsupported SquareFormer attack_summary schema/features: schema=${this.meta.attack_summary_schema} features=${attackFeatures}`);
      }
      const attack = new Float32Array(boards.length * 64 * attackFeatures);
      for (let i = 0; i < boards.length; i++) {
        const row = threatgraphSquareSummaryV1(evalBoards[i]);
        const mask = normalized[i].attackSummaryChannelMask;
        if (mask) {
          if (mask.length !== attackFeatures)
            throw new Error(`attackSummaryChannelMask length ${mask.length} does not match attack features ${attackFeatures}`);
          for (let sq = 0; sq < 64; sq++) {
            const base = sq * attackFeatures;
            for (let ch = 0; ch < attackFeatures; ch++) row[base + ch] *= Number(mask[ch] ?? 0);
          }
        }
        attack.set(row, i * 64 * attackFeatures);
      }
      feeds.attack_summary = new ort.Tensor('float32', attack, [boards.length, 64, attackFeatures]);
    }
    const tAttack = ort.tinyLeelaNowMs();
    const avWidth = Math.max(1, Number(this.meta.onnx_fixed_legal_moves ?? this.meta.max_legal_moves ?? 0));
    const fetches = selectedSquareformerOutputs(this.session);
    const tRun0 = ort.tinyLeelaNowMs();
    const outputs = await this.runExclusive(async () => {
      if (this.destroyed) throw new Error('SquareFormer evaluator is destroyed');
      const result = fetches ? await this.session.run(feeds, fetches) : await this.session.run(feeds);
      // GPU-located outputs (?ortGpuOutputs) are read before the session can be released.
      await ort.downloadOrtOutputs(result);
      return result;
    });
    const tRun1 = ort.tinyLeelaNowMs();
    const policyRaw = requiredFloatOutput(outputs, 'policy');
    const wdlRaw = requiredFloatOutput(outputs, 'wdl');
    const wdlSf18Raw = optionalFloatOutput(outputs, 'wdl_sf18');
    const avRaw = optionalFloatOutput(outputs, 'action_values');
    const rankRaw = optionalFloatOutput(outputs, 'rank_scores');
    const regretRaw = optionalFloatOutput(outputs, 'regrets');
    const policySize = this.meta.policy_size;
    const out = boards.map((_board, i) => {
      const evalLegal = evalContexts[i]?.legalMoves ?? legalMoves(evalBoards[i]);
      const policyRow = policyRaw.subarray(i * policySize, (i + 1) * policySize);
      const logits = evalLegal.map((move) => Number(policyRow[moveToSquareformerPolicyIndex(move)] ?? -100));
      const probs = softmax(logits.map((logit) => logit / (this.settings.policyTemperature ?? 1)));
      const policy = new Map<number, number>();
      const actionValues = avRaw ? new Map<number, number>() : undefined;
      const rankScores = rankRaw ? new Map<number, number>() : undefined;
      const regrets = regretRaw ? new Map<number, number>() : undefined;
      evalLegal.forEach((move, j) => {
        const originalMove = normalizedMoveToOriginal(move, normalized[i].flipped);
        const actionId = moveToActionId(originalMove);
        policy.set(actionId, probs[j] ?? 0);
        if (avRaw && j < avWidth) actionValues?.set(actionId, Number(avRaw[i * avWidth + j] ?? 0));
        if (rankRaw && j < avWidth) rankScores?.set(actionId, Number(rankRaw[i * avWidth + j] ?? 0));
        if (regretRaw && j < avWidth) regrets?.set(actionId, Number(regretRaw[i * avWidth + j] ?? 0));
      });
      const wdl = softmax(wdlRaw.subarray(i * 3, i * 3 + 3));
      const wdlSf18 = wdlSf18Raw ? softmax(wdlSf18Raw.subarray(i * 3, i * 3 + 3)) : null;
      return {
        policy,
        wdl: [wdl[0] ?? 0, wdl[1] ?? 0, wdl[2] ?? 0] as [number, number, number],
        ...(wdlSf18 ? { auxiliaryWdls: { wdl_sf18: [wdlSf18[0] ?? 0, wdlSf18[1] ?? 0, wdlSf18[2] ?? 0] as [number, number, number] } } : {}),
        actionValues,
        rankScores,
        regrets,
      };
    });
    const tDone = ort.tinyLeelaNowMs();
    ort.tinyLeelaLogLatency('squareformer.evaluateBatch', {
      batch: boards.length,
      compact,
      indexDtype,
      attackFeatures,
      outputs: Object.keys(outputs).join(','),
      normalizeMs: tNormalized - t0,
      encodeMs: tEncoded - tNormalized,
      attackMs: tAttack - tEncoded,
      ortRunMs: tRun1 - tRun0,
      postprocessMs: tDone - tRun1,
      totalMs: tDone - t0,
    });
    return out;
  }

  private runExclusive<T>(fn: () => Promise<T>): Promise<T> {
    return this.queue.run(fn);
  }

  /** Awaitable teardown for owners that must not overlap resident sessions. */
  dispose(): Promise<void> {
    if (!this.disposal) {
      this.destroyed = true;
      this.inputCache.clear();
      this.disposal = this.queue.idle().then(() => ort.releaseOrtSession(this.session));
    }
    return this.disposal;
  }

  destroy(): void {
    void this.dispose().catch(() => undefined);
  }
}

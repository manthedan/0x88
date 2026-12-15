import * as v from 'valibot';
import { isPinnedCentipawnOnnx } from './centipawnModel.ts';
import type { Evaluator } from './evaluator.ts';
import type { CreateOrtSessionOptions, Laq2UnpackStats } from './ortRuntime.ts';
import { type BrowserRuntimeAuditDetail, publishBrowserRuntimeAudit } from './runtimeAudit.ts';
import {
  type BrowserRuntimeSelector,
  centipawnModelIdForUrls,
  modelMetaUrl,
  parseBrowserRuntimeSelector,
  squareformerModelSettings,
} from './runtimeRegistry.ts';
import { SquareFormerMetaSchema } from './squareFormerMetaSchema.ts';
import { SquareFormerEvaluator, type SquareFormerMeta } from './squareformerEvaluator.ts';

export type BrowserSquareformerRuntimeSpec = {
  id?: string;
  label?: string;
  modelId?: string;
  onnx: string;
  meta?: string;
  runtime?: BrowserRuntimeSelector | string;
};

export type BrowserRuntimeEvaluatorResult = {
  evaluator: Evaluator;
  meta: SquareFormerMeta;
  modelId: string;
  requestedRuntime: BrowserRuntimeSelector;
  resolvedRuntime: 'ort' | 'tvmjs-webgpu-fallback-ort' | 'custom-webgpu-fallback-ort';
  fallbackReason?: string;
  laq2Unpack?: Laq2UnpackStats;
};

export async function createBrowserSquareformerRuntimeEvaluator(
  spec: BrowserSquareformerRuntimeSpec,
  options: {
    params?: URLSearchParams;
    runtime?: string | null;
    signal?: AbortSignal;
    sessionOptions?: CreateOrtSessionOptions;
    audit?: Partial<BrowserRuntimeAuditDetail>;
  } = {},
): Promise<BrowserRuntimeEvaluatorResult> {
  const { params, sessionOptions } = options;
  const signal = options.signal ?? sessionOptions?.signal;
  const metaUrl = modelMetaUrl(spec.onnx, spec.meta);
  const res = await fetch(metaUrl, { signal });
  if (!res.ok) throw new Error(`${metaUrl}: ${res.status} ${res.statusText}`);
  const meta = v.parse(SquareFormerMetaSchema, await res.json());
  signal?.throwIfAborted();

  const urlModelId = centipawnModelIdForUrls(spec.onnx, metaUrl);
  const pinnedModelId = isPinnedCentipawnOnnx(spec.onnx) ? centipawnModelIdForUrls(spec.onnx) : null;
  const modelId = pinnedModelId ?? urlModelId ?? spec.modelId ?? spec.id ?? spec.onnx;

  const requestedRuntime = parseBrowserRuntimeSelector(options.runtime ?? spec.runtime ?? params?.get('runtime'));
  const compiledRequested = requestedRuntime === 'tvmjs-webgpu' || requestedRuntime === 'custom-webgpu';
  const fallbackReason = compiledRequested ? `${modelId} is ORT-only; compiled runtimes target an older graph` : undefined;
  const resolvedRuntime = compiledRequested ? (`${requestedRuntime}-fallback-ort` as const) : 'ort';
  if (fallbackReason) console.warn('Centipawn compiled runtime unavailable; falling back to ORT SquareFormer.', { modelId, fallbackReason });

  let laq2Unpack: Laq2UnpackStats | undefined;
  const evaluator = await SquareFormerEvaluator.create(spec.onnx, meta, squareformerModelSettings(modelId), {
    ...sessionOptions,
    onLaq2Unpack(stats) {
      laq2Unpack = stats;
      sessionOptions?.onLaq2Unpack?.(stats);
    },
    verifiedCentipawn: isPinnedCentipawnOnnx(spec.onnx),
    signal,
  });
  publishBrowserRuntimeAudit({
    source: 'createBrowserSquareformerRuntimeEvaluator',
    family: 'centipawn',
    engineLabel: spec.label,
    modelId,
    modelUrl: spec.onnx,
    metaUrl,
    laq2Unpack,
    requestedRuntime,
    resolvedRuntime,
    ...(fallbackReason ? { fallbackReason } : {}),
    ...options.audit,
  });
  return { evaluator, meta, modelId, laq2Unpack, requestedRuntime, resolvedRuntime, ...(fallbackReason ? { fallbackReason } : {}) };
}

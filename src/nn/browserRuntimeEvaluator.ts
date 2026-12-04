import * as v from 'valibot';
import { isPinnedCentipawnOnnx } from './centipawnModel.ts';
import type { Evaluator } from './evaluator.ts';
import { type BrowserRuntimeAuditDetail, publishBrowserRuntimeAudit } from './runtimeAudit.ts';
import {
  type BrowserRuntimeSelector,
  centipawnModelIdForUrls,
  parseBrowserRuntimeSelector,
  S4FIX_V_EMA_MODEL_ID,
  squareformerModelSettings,
} from './runtimeRegistry.ts';
import { SquareFormerMetaSchema } from './squareFormerMetaSchema.ts';
import { SquareFormerEvaluator, type SquareFormerMeta } from './squareformerEvaluator.ts';

export type BrowserSquareformerRuntimeSpec = {
  id?: string;
  label?: string;
  modelId?: string;
  onnx: string;
  meta: string;
  runtime?: BrowserRuntimeSelector | string;
};

export type BrowserRuntimeEvaluatorResult = {
  evaluator: Evaluator;
  meta: SquareFormerMeta;
  modelId: string;
  requestedRuntime: BrowserRuntimeSelector;
  resolvedRuntime: 'ort' | 'tvmjs-webgpu-fallback-ort' | 'custom-webgpu-fallback-ort';
  fallbackReason?: string;
};

export async function createBrowserSquareformerRuntimeEvaluator(
  spec: BrowserSquareformerRuntimeSpec,
  options: {
    params?: URLSearchParams;
    runtime?: string | null;
    signal?: AbortSignal;
    audit?: Partial<BrowserRuntimeAuditDetail>;
  } = {},
): Promise<BrowserRuntimeEvaluatorResult> {
  const { params, signal } = options;
  const res = await fetch(spec.meta, { signal });
  if (!res.ok) throw new Error(`${spec.meta}: ${res.status} ${res.statusText}`);
  const meta = v.parse(SquareFormerMetaSchema, await res.json());
  signal?.throwIfAborted();

  const urlModelId = centipawnModelIdForUrls(spec.onnx, spec.meta);
  const modelId =
    isPinnedCentipawnOnnx(spec.onnx) || urlModelId === S4FIX_V_EMA_MODEL_ID ? S4FIX_V_EMA_MODEL_ID : (spec.modelId ?? urlModelId ?? spec.id ?? spec.onnx);

  const requestedRuntime = parseBrowserRuntimeSelector(options.runtime ?? spec.runtime ?? params?.get('runtime'));
  const compiledRequested = requestedRuntime === 'tvmjs-webgpu' || requestedRuntime === 'custom-webgpu';
  const fallbackReason = compiledRequested ? 's4fix-v-ema is ORT-only; compiled runtimes target an older graph' : undefined;
  const resolvedRuntime = compiledRequested ? (`${requestedRuntime}-fallback-ort` as const) : 'ort';
  if (fallbackReason) console.warn('Centipawn compiled runtime unavailable; falling back to ORT SquareFormer.', { modelId, fallbackReason });

  const evaluator = await SquareFormerEvaluator.create(spec.onnx, meta, squareformerModelSettings(modelId), {
    verifiedCentipawn: isPinnedCentipawnOnnx(spec.onnx),
    signal,
  });
  publishBrowserRuntimeAudit({
    source: 'createBrowserSquareformerRuntimeEvaluator',
    family: 'centipawn',
    engineLabel: spec.label,
    modelId,
    modelUrl: spec.onnx,
    metaUrl: spec.meta,
    requestedRuntime,
    resolvedRuntime,
    ...(fallbackReason ? { fallbackReason } : {}),
    ...options.audit,
  });
  return { evaluator, meta, modelId, requestedRuntime, resolvedRuntime, ...(fallbackReason ? { fallbackReason } : {}) };
}

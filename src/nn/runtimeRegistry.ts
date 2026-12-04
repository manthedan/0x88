export type BrowserRuntimeSelector = 'auto' | 'ort' | 'tvmjs-webgpu' | 'custom-webgpu';

export const S4FIX_V_EMA_MODEL_ID = 's4fix-v-ema';

/** Registered Centipawn model id named by served file URLs, or null for an unregistered model. */
export function centipawnModelIdForUrls(...urls: string[]): string | null {
  const text = urls.join(' ');
  if (text.includes('s4fix_v_ema') || text.includes(S4FIX_V_EMA_MODEL_ID)) return S4FIX_V_EMA_MODEL_ID;
  return null;
}

export function squareformerModelSettings(modelId: string): { policyTemperature: number; nativeHistory: boolean } {
  return modelId === S4FIX_V_EMA_MODEL_ID ? { policyTemperature: 2, nativeHistory: true } : { policyTemperature: 1, nativeHistory: false };
}

export function parseBrowserRuntimeSelector(value: string | null | undefined): BrowserRuntimeSelector {
  const normalized = String(value ?? '')
    .trim()
    .toLowerCase()
    .replace(/_/g, '-');
  if (normalized === '' || normalized === 'auto') return 'auto';
  if (normalized === 'ort' || normalized === 'onnx' || normalized === 'onnxruntime' || normalized === 'baseline') return 'ort';
  if (normalized === 'tvmjs' || normalized === 'tvmjs-webgpu' || normalized === 'webgpu-tvmjs' || normalized === 'compiled-webgpu') return 'tvmjs-webgpu';
  if (normalized === 'custom-webgpu' || normalized === 'webgpu-custom' || normalized === 'tvm-hybrid' || normalized === 'hybrid') return 'custom-webgpu';
  return 'auto';
}

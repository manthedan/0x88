export type BrowserRuntimeSelector = 'auto' | 'ort' | 'tvmjs-webgpu' | 'custom-webgpu';

export const S4_CD400K_MODEL_ID = 's4-cd400k';
export const S4_ARMD_A_MODEL_ID = 's4-armD-A';
export const S4FIX_V_EMA_MODEL_ID = 's4fix-v-ema';
export const DEFAULT_CENTIPAWN_MODEL_ID = S4_CD400K_MODEL_ID;

export const CENTIPAWN_MODELS = [
  {
    id: S4_CD400K_MODEL_ID,
    label: 's4-cd400k · 1.5 MB (default)',
    approxDownloadMb: '1.5',
    path: '/models/s4_cd400k_laqm2_qat_1p5M.laq2',
    aliases: ['s4_cd400k'],
  },
  {
    id: S4_ARMD_A_MODEL_ID,
    label: 's4-armD-A · 3.0 MB (strongest)',
    approxDownloadMb: '3.0',
    path: '/models/armD_s4A_laqm2_3p1M.laq2',
    aliases: ['armD_s4A_laqm2_3p1M', 's4_armD_A'],
  },
  {
    id: S4FIX_V_EMA_MODEL_ID,
    label: 's4fix-v-ema · 4.1 MB (fastest WASM)',
    approxDownloadMb: '4.1',
    path: '/models/s4fix_v_ema.onnx',
    aliases: ['s4fix_v_ema'],
  },
] as const;

export type CentipawnModelId = (typeof CENTIPAWN_MODELS)[number]['id'];

export function isCentipawnModelId(value: string | null | undefined): value is CentipawnModelId {
  return CENTIPAWN_MODELS.some((model) => model.id === value);
}

export function centipawnModelSpec(id: string | null | undefined) {
  return CENTIPAWN_MODELS.find((model) => model.id === id);
}

export function modelMetaUrl(model: string, explicit?: string | null): string {
  if (explicit) return explicit;
  const path = model.split(/[?#]/, 1)[0];
  const suffix = /\.(?:onnx|laq2(?:\.br)?)$/i;
  if (!suffix.test(path)) throw new Error('Specify a metadata URL for models without an ONNX or LAQ2 filename');
  return path.replace(suffix, '.meta.json') + model.slice(path.length);
}

/** Prefer the model filename to a shared metadata filename. Ignore query and fragment values. */
export function centipawnModelIdForUrls(...urls: string[]): string | null {
  for (const url of urls) {
    const rawFile = url.split(/[?#]/, 1)[0].split('/').pop() ?? '';
    let file = rawFile;
    try {
      file = decodeURIComponent(rawFile);
    } catch {}
    for (const { id, aliases } of CENTIPAWN_MODELS) {
      if ([id, ...aliases].some((name) => file === name || file.startsWith(name + '.') || file.startsWith(name + '_'))) return id;
    }
  }
  return null;
}

export function squareformerModelSettings(modelId: string): { policyTemperature: number; nativeHistory: boolean } {
  return CENTIPAWN_MODELS.some((model) => model.id === modelId)
    ? { policyTemperature: 2, nativeHistory: true }
    : { policyTemperature: 1, nativeHistory: false };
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

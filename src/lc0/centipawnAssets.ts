import { CENTIPAWN_MODELS, centipawnModelIdForUrls, modelMetaUrl } from '../nn/runtimeRegistry.ts';
import { resolvePublicAssetUrl } from './assetUrls.ts';
import { isV0DeployProfile } from './engineCatalog.ts';

function modelPath(raw: string | null) {
  if (!raw) return;
  try {
    const origin = typeof location === 'undefined' ? 'http://localhost' : location.origin;
    const url = new URL(raw, origin);
    if (url.origin === origin && (url.pathname.startsWith('/models/') || url.pathname.startsWith('/laq2-models/'))) {
      const suffix = raw.search(/[?#]/);
      return url.pathname + (suffix < 0 ? '' : raw.slice(suffix));
    }
  } catch {}
}

/** Explicit model variants (Play selector, Analysis row, Arena seat) take precedence over page-wide overrides. */
export function centipawnAssets(params = new URLSearchParams(), variant?: string) {
  const shipped = CENTIPAWN_MODELS[0];
  const seat = CENTIPAWN_MODELS.find((model) => model.id === variant);
  const requested = CENTIPAWN_MODELS.find((model) => model.id === params.get('centipawnModelId'));
  const explicitOverride = isV0DeployProfile() ? undefined : modelPath(params.get('centipawnModel') ?? params.get('centipawnOnnx'));
  const path = seat?.path ?? explicitOverride ?? requested?.path ?? shipped.path;
  const metaPath = modelMetaUrl(path, seat || isV0DeployProfile() ? undefined : modelPath(params.get('centipawnMeta')));
  const onnx = resolvePublicAssetUrl(path);
  const meta = resolvePublicAssetUrl(metaPath);
  return { onnx, meta, modelId: centipawnModelIdForUrls(onnx, meta) ?? onnx };
}

import { createReadStream } from 'node:fs';
import { realpath, stat } from 'node:fs/promises';
import { isAbsolute, relative, resolve, sep } from 'node:path';
import { pipeline } from 'node:stream/promises';
import type { Connect, Plugin } from 'vite';
import { CENTIPAWN_MODELS, modelMetaUrl } from './src/nn/runtimeRegistry.ts';

function acceptsBrotli(header = ''): boolean {
  return header.split(',').some((token) => {
    const match = /^\s*br\s*(?:;\s*q\s*=\s*(0(?:\.\d{0,3})?|1(?:\.0{0,3})?))?\s*$/i.exec(token);
    return match != null && Number(match[1] ?? 1) > 0;
  });
}

async function findFile(root: string, name: string) {
  try {
    const base = await realpath(root);
    const file = await realpath(resolve(base, name));
    const rel = relative(base, file);
    // A link named like a bundle must not expose unrelated files inside the mount.
    if (!/\.(?:laq2(?:\.br)?|meta\.json)$/i.test(file)) return;
    if (isAbsolute(rel) || rel === '..' || rel.startsWith('..' + sep)) return;
    const info = await stat(file);
    if (info.isFile()) return { file, size: info.size };
  } catch (err) {
    if (!['ENOENT', 'ENOTDIR'].includes((err as NodeJS.ErrnoException).code ?? '')) throw err;
  }
}

function laq2Middleware(publicDir: string, externalDir = process.env.TL2_LAQ2_DIR): Connect.NextHandleFunction {
  return async (req, res, next) => {
    if (req.method !== 'GET' && req.method !== 'HEAD') return next();
    let path: string;
    try {
      path = decodeURIComponent((req.url ?? '').split('?', 1)[0]);
    } catch {
      return res.writeHead(400).end();
    }
    const external = !!externalDir && path.startsWith('/laq2-models/');
    const metadata = external && /\.meta\.json$/i.test(path);
    if (!metadata && !/\.laq2(?:\.br)?$/i.test(path)) {
      if (external) return res.writeHead(404).end();
      return next();
    }
    if (!path.startsWith('/') || /[\\\0]/.test(path) || path.split('/').includes('..')) return res.writeHead(403).end();

    // public/models can itself be a configured symlink. Confine nested links to that mount.
    const mount = external ? '/laq2-models/' : path.startsWith('/models/') ? '/models/' : '/';
    const root = external ? externalDir : resolve(publicDir, mount.slice(1));
    const name = path.slice(mount.length);
    if (isAbsolute(name) || name.includes(':')) return res.writeHead(403).end();
    const explicitBr = /\.br$/i.test(name);
    const br = acceptsBrotli(req.headers['accept-encoding']);
    if (!metadata) res.appendHeader('Vary', 'Accept-Encoding');
    if (explicitBr && !br) return res.writeHead(406).end();
    try {
      const compressed = !metadata && br && (await findFile(root, explicitBr ? name : name + '.br'));
      const asset = compressed || (!explicitBr && (await findFile(root, name)));
      if (!asset && metadata && CENTIPAWN_MODELS.some((model) => /\.laq2$/i.test(model.path) && modelMetaUrl(model.path).split('/').pop() === name)) {
        res.setHeader('Content-Type', 'application/json');
        return res.end(req.method === 'HEAD' ? undefined : JSON.stringify(benchmarkMeta));
      }
      if (!asset) return res.writeHead(404).end();
      if (compressed) res.setHeader('Content-Encoding', 'br');
      res.setHeader('Content-Type', metadata ? 'application/json' : 'application/octet-stream');
      res.setHeader('Content-Length', asset.size);
      if (req.method === 'HEAD') return res.end();
      await pipeline(createReadStream(asset.file), res);
    } catch (error) {
      // A canceled model load can close the socket while pipeline is flushing.
      if (res.destroyed && (error as NodeJS.ErrnoException).code === 'ERR_STREAM_PREMATURE_CLOSE') return;
      next(error);
    }
  };
}

export function laq2Plugin(assetsDir?: string, previewDir?: string): Plugin {
  return {
    name: '0x88-laq2',
    enforce: 'pre',
    configureServer(server) {
      server.middlewares.use(laq2Middleware(assetsDir ?? server.config.publicDir));
    },
    configurePreviewServer(server) {
      server.middlewares.use(laq2Middleware(previewDir ?? resolve(server.config.root, server.config.build.outDir)));
    },
  };
}

// The dynamic campaign bundles ship without sidecars. Only these two exports
// share this verified input contract. Explicit metadata always wins.
export const benchmarkMeta = {
  kind: 'squareformer_v2',
  input_dim: 112,
  token_features: 24,
  input_mode: 'embedding',
  input_format: 'compact_uint8_embeddings',
  policy_size: 20480,
  history_plies: 7,
  board_normalization: 'stm_white_rankflip_v1',
  attack_summary_feature_count: 28,
  attack_summary_schema: 'threatgraph_square_summary_v1',
  attack_summary_scale: 8,
  input_index_dtype: 'int64',
  onnx_dynamic_batch: true,
} as const;

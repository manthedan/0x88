#!/usr/bin/env node
import { existsSync, readdirSync, rmSync, statSync } from 'node:fs';
import { join, relative, resolve } from 'node:path';
import { EXTERNAL_ENGINE_ARTIFACT_DIRECTORIES, isExternalArtifactName } from './engine_artifact_registry.mjs';
import { isSameOriginThreadedStockfishScript } from './prepare_netlify_r2_public_assets.mjs';

const root = resolve(process.argv[2] ?? 'dist-client');

const removed = [];

function remove(path) {
  if (!existsSync(path)) return;
  const stat = statSync(path);
  rmSync(path, { recursive: true, force: true });
  removed.push({ path: relative(process.cwd(), path), kind: stat.isDirectory() ? 'directory' : 'file', bytes: stat.isFile() ? stat.size : undefined });
}

function removeMatchingFiles(dir, predicate) {
  if (!existsSync(dir)) return;
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) {
      if (predicate(entry.name, path, true)) remove(path);
      else removeMatchingFiles(path, predicate);
    } else if (predicate(entry.name, path, false)) {
      remove(path);
    }
  }
}

// The R2 deployment serves model and engine blobs from the artifact host. Keep
// lightweight manifests/docs in dist for diagnostics, but remove local blobs,
// generated sidecars, source archives, and precompressed copies so Netlify only
// hosts the app shell.
removeMatchingFiles(join(root, 'models', 'lc0'), (name, _path, isDir) => (isDir ? name.endsWith('.lc0web') : /\.onnx(?:\.(?:br|gz))?$/.test(name)));
removeMatchingFiles(join(root, 'models', 'maia3'), (name, _path, isDir) => !isDir && /\.onnx(?:\.(?:br|gz))?$/.test(name));
removeMatchingFiles(join(root, 'models'), (name, _path, isDir) => !isDir && /\.laq2(?:\.(?:br|gz))?$/.test(name));
remove(join(root, 'models', 's4fix_v_ema.onnx'));
remove(join(root, 'models', 'bt4_soap_rem_c19000_final.onnx'));
remove(join(root, 'models', 'monty'));
remove(join(root, 'monty'));
for (const dir of EXTERNAL_ENGINE_ARTIFACT_DIRECTORIES) {
  removeMatchingFiles(join(root, dir), (name, path, isDir) =>
    isDir ? false : !isSameOriginThreadedStockfishScript(relative(root, path)) && isExternalArtifactName(name),
  );
}

console.log(JSON.stringify({ status: 'EXTERNAL_DEPLOY_ASSET_PRUNE_DONE', root: relative(process.cwd(), root) || '.', removed }, null, 2));

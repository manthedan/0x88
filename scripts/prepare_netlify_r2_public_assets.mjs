#!/usr/bin/env node
import { existsSync, lstatSync, readdirSync, statSync } from 'node:fs';
import { copyFile, link, mkdir, readFile, rm } from 'node:fs/promises';
import { dirname, join, relative, resolve } from 'node:path';
import { engineArtifacts } from '../src/lc0/engineArtifacts.ts';
import { EXTERNAL_ENGINE_ARTIFACT_DIRECTORIES, isExternalArtifactName } from './engine_artifact_registry.mjs';
import { isRequiredOrtRuntimeAsset } from './ort_runtime_assets.mjs';

const externalArtifactDirectories = new Set(EXTERNAL_ENGINE_ARTIFACT_DIRECTORIES);
const sameOriginThreadedStockfishScripts = new Set(['stockfish/stockfish-19-lite.js', 'stockfish/stockfish-19.js']);

// npm supplies these loaders via symlinks, independently of the pinned R2 release.
export async function verifyThreadedStockfishScripts(root) {
  for (const path of sameOriginThreadedStockfishScripts) {
    const url = '/' + path;
    if (!engineArtifacts.pin(url)) throw new Error('Missing engine pin for ' + url);
    await engineArtifacts.verify(url, await readFile(join(root, path)));
  }
}

export function isSameOriginThreadedStockfishScript(relPath) {
  return sameOriginThreadedStockfishScripts.has(relPath.replace(/\\/g, '/'));
}

export function shouldSkipR2PublicAsset(relPath, isDir) {
  const normalized = relPath.replace(/\\/g, '/');
  const parts = normalized.split('/');
  const name = parts[parts.length - 1] ?? '';
  if (parts[0] === 'artifacts') return true;
  if (parts[0] === 'models' && parts[1] === 'lc0') return isDir ? name.endsWith('.lc0web') : name.endsWith('.onnx');
  if (parts[0] === 'models' && parts[1] === 'maia3') return !isDir && name.endsWith('.onnx');
  if (parts[0] === 'models' && !isDir && (name.endsWith('.laq2') || ['s4fix_v_ema.onnx', 'bt4_soap_rem_c19000_final.onnx'].includes(name))) return true;
  if (parts[0] === 'ort' && !isDir) return !isRequiredOrtRuntimeAsset(name);
  if (!isDir && isSameOriginThreadedStockfishScript(normalized)) return false;
  if (externalArtifactDirectories.has(parts[0])) return !isDir && isExternalArtifactName(name);
  return false;
}

async function linkOrCopy(source, target) {
  await mkdir(dirname(target), { recursive: true });
  if (lstatSync(source).isSymbolicLink()) {
    await copyFile(source, target);
    return;
  }
  try {
    await link(source, target);
  } catch {
    await copyFile(source, target);
  }
}

export async function prepareNetlifyR2PublicAssets(sourceRoot, targetRoot) {
  const source = resolve(sourceRoot);
  const target = resolve(targetRoot);
  if (!existsSync(source)) throw new Error(`Missing public asset root: ${source}`);
  await rm(target, { recursive: true, force: true });
  await mkdir(target, { recursive: true });
  const summary = { copiedFiles: 0, copiedBytes: 0, skippedFiles: 0, skippedBytes: 0, skippedDirs: 0 };

  async function walk(dir) {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const sourcePath = join(dir, entry.name);
      const rel = relative(source, sourcePath);
      const isRealDirectory = entry.isDirectory() || (entry.isSymbolicLink() && existsSync(sourcePath) && statSync(sourcePath).isDirectory());
      const isRealFile = entry.isFile() || (entry.isSymbolicLink() && existsSync(sourcePath) && statSync(sourcePath).isFile());
      if (shouldSkipR2PublicAsset(rel, isRealDirectory)) {
        if (isRealDirectory) summary.skippedDirs += 1;
        else {
          summary.skippedFiles += 1;
          summary.skippedBytes += lstatSync(sourcePath).size;
        }
        continue;
      }
      if (isRealDirectory) {
        await walk(sourcePath);
      } else if (isRealFile) {
        await linkOrCopy(sourcePath, join(target, rel));
        summary.copiedFiles += 1;
        summary.copiedBytes += statSync(sourcePath).size;
      }
    }
  }

  await walk(source);
  return { source: relative(process.cwd(), source) || '.', target: relative(process.cwd(), target) || '.', ...summary };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const source = process.argv[2] ?? 'public';
  const target = process.argv[3];
  if (!target) {
    console.error('Usage: node scripts/prepare_netlify_r2_public_assets.mjs SOURCE TARGET');
    process.exit(1);
  }
  prepareNetlifyR2PublicAssets(source, target)
    .then((summary) => console.log(JSON.stringify({ status: 'R2_PUBLIC_ASSETS_PREPARED', ...summary }, null, 2)))
    .catch((error) => {
      console.error(error);
      process.exit(1);
    });
}

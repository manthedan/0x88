// Runs trusted release artifacts from this checkout. No downloads or model staging.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { liteSingle, probePositions, probeStockfish } from './lib/stockfish_probe.mjs';
import { STOCKFISH_RELEASE as pin, stockfishArtifactBases } from './stockfish_release_config.mjs';

const sha = (data) => createHash('sha256').update(data).digest('hex');
const json = (path) => JSON.parse(readFileSync(path, 'utf8'));

export function verifyPairFile(manifest, path) {
  const entries = manifest.artifacts.filter((a) => a.path === path);
  assert.equal(entries.length, 1, 'Missing or duplicate manifest entry for ' + path);
  const [{ bytes, sha256 }] = entries;
  let data = readFileSync(path);
  if (data.length < 256 && data.toString().startsWith('version https://git-lfs.github.com/spec/v1')) {
    // Accept a pointer only if both the pointer and local object match the pin.
    assert.match(sha256, /^[0-9a-f]{64}$/);
    assert.equal(
      data.toString().trim(),
      `version https://git-lfs.github.com/spec/v1\noid sha256:${sha256}\nsize ${bytes}`,
      path + ' unresolved or stale LFS pointer',
    );
    const objects = execFileSync('git', ['rev-parse', '--git-path', 'lfs/objects'], { encoding: 'utf8' }).trim();
    data = readFileSync(join(objects, sha256.slice(0, 2), sha256.slice(2, 4), sha256));
  }
  assert.equal(data.length, bytes, path + ' size');
  assert.equal(sha(data), sha256, path + ' digest');
  return data;
}

export function verifySearches(reference, candidate, expected) {
  assert.ok(expected > 0 && reference.length === expected && candidate.length === expected, 'incomplete parity run');
  for (const [i, r] of reference.entries()) {
    assert.deepEqual(candidate[i], r, `${r.id} depth ${r.depth}: expected ${JSON.stringify(r)}, got ${JSON.stringify(candidate[i])}`);
  }
}

export async function verifyStockfishLite(manifest) {
  assert.equal(manifest.engine, 'stockfish');
  assert.equal(manifest.upstream.version, pin.version);
  assert.equal(manifest.upstream.commit, pin.commit);
  assert.equal(json('package.json').dependencies.stockfish, pin.version);
  assert.equal(json('node_modules/stockfish/package.json').version, pin.version);
  const dir = mkdtempSync(join(tmpdir(), '0x88-sf-'));
  try {
    const paths = ['lite-single', 'lite-single-relaxed'].map((suffix, i) => {
      const base = stockfishArtifactBases.find((name) => name.endsWith('-' + suffix));
      assert.ok(base);
      for (const ext of ['js', 'wasm']) {
        const data = verifyPairFile(manifest, `public/stockfish/${base}.${ext}`);
        if (!i) assert.equal(sha(data), sha(readFileSync(liteSingle.replace(/\.js$/, '.' + ext))), 'baseline differs from npm ' + ext);
        writeFileSync(join(dir, base + '.' + ext), data);
      }
      return join(dir, base + '.js');
    });
    const positions = probePositions();
    assert.equal(new Set(positions.map((p) => p.id)).size, positions.length);
    assert.ok(positions.length >= 16, 'probe suite shrank');
    const depths = [8, 12, 16];
    const reference = await probeStockfish(positions, depths, paths[0]);
    const candidate = await probeStockfish(positions, depths, paths[1]);
    verifySearches(reference, candidate, positions.length * depths.length);
    return { version: pin.version, positions: positions.length, depths, matched: reference.length, sha256: sha(JSON.stringify(reference)) };
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const manifest = json(`public/stockfish/stockfish-${pin.version}.manifest.json`);
  console.log(JSON.stringify(await verifyStockfishLite(manifest), null, 2));
}

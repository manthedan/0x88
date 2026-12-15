import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

const MODEL_URL = '/models/s4fix_v_ema.onnx';
const META_URL = '/models/s4fix_v_ema.meta.json';
const SHIPPED_URLS = [
  '/models/s4_cd400k_laqm2_qat_1p5M.laq2',
  '/models/s4_cd400k_laqm2_qat_1p5M.meta.json',
  '/models/armD_s4A_laqm2_3p1M.laq2',
  '/models/armD_s4A_laqm2_3p1M.meta.json',
  MODEL_URL,
  META_URL,
];

async function sha256(path) {
  return createHash('sha256')
    .update(await readFile(path))
    .digest('hex');
}

test('Centipawn production manifest matches the tracked models and metadata', async () => {
  const manifest = JSON.parse(await readFile('public/models/centipawn.manifest.json', 'utf8'));
  for (const entry of manifest.models) {
    const path = `public/models/${entry.file}`;
    const bytes = await readFile(path);
    assert.equal(bytes.byteLength, entry.bytes, `${entry.file} byte length`);
    assert.equal(await sha256(path), entry.sha256, `${entry.file} sha256`);
  }
  assert.deepEqual(
    manifest.models.map((entry) => entry.url),
    SHIPPED_URLS,
  );
});

test('stable artifact release maps the Centipawn logical URLs to immutable blobs', async () => {
  const channel = JSON.parse(await readFile('public/channels/stable.json', 'utf8'));
  const release = JSON.parse(await readFile(`public${channel.releaseManifestUrl}`, 'utf8'));
  assert.equal(release.releaseId, channel.releaseId);
  for (const logicalUrl of [...SHIPPED_URLS, '/models/centipawn.manifest.json']) {
    const artifact = release.artifacts.find((entry) => entry.logicalUrl === logicalUrl);
    assert.ok(artifact, `missing ${logicalUrl}`);
    assert.match(artifact.url ?? artifact.artifactUrl, /^https:\/\/assets\.0x88\.app\/artifacts\/sha256\/[a-f0-9]{64}\//);
  }
});

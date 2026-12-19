import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { pathToFileURL } from 'node:url';
import { parseFen, START_FEN } from '../src/chess/board.ts';
import { createBrowserSquareformerRuntimeEvaluator } from '../src/nn/browserRuntimeEvaluator.ts';
import { isLaq2Bytes, isLaq2UrlOrPath, unpackLaq2ToOnnx } from '../src/nn/laqm2.ts';
import { collectOrtRuntimeDiagnostics, getLastLaq2UnpackStats, resolveOrtModelInput } from '../src/nn/ortRuntime.ts';
import { squareformerModelSettings } from '../src/nn/runtimeRegistry.ts';
import { SquareFormerEvaluator } from '../src/nn/squareformerEvaluator.ts';
import { benchmarkMeta } from '../vite.laq2.ts';

function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    c ^= bytes[i];
    for (let k = 0; k < 8; k++) c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  }
  return (c ^ 0xffffffff) >>> 0;
}

function buildLaq2(prefix, skel, suffix, numTensors, payload) {
  const body = new Uint8Array(prefix.length + skel.length + suffix.length + payload.length);
  let p = 0;
  body.set(prefix, p);
  p += prefix.length;
  body.set(skel, p);
  p += skel.length;
  body.set(suffix, p);
  p += suffix.length;
  body.set(payload, p);
  const out = new Uint8Array(28 + body.length);
  out.set([0x4c, 0x41, 0x51, 0x32], 0);
  const dv = new DataView(out.buffer);
  dv.setUint16(4, 1, true);
  dv.setUint16(6, 0, true);
  dv.setUint32(8, prefix.length, true);
  dv.setUint32(12, skel.length, true);
  dv.setUint32(16, suffix.length, true);
  dv.setUint32(20, numTensors, true);
  dv.setUint32(24, crc32(body), true);
  out.set(body, 28);
  return out;
}

function bitpackLsb(indices, bits) {
  const totalBytes = Math.ceil((indices.length * bits) / 8);
  const out = new Uint8Array(totalBytes);
  let bitPos = 0;
  for (const val of indices) {
    const byteIdx = bitPos >>> 3;
    const bitOff = bitPos & 7;
    const shifted = val << bitOff;
    out[byteIdx] |= shifted & 0xff;
    if (byteIdx + 1 < out.length) out[byteIdx + 1] |= (shifted >>> 8) & 0xff;
    bitPos += bits;
  }
  return out;
}

function concatBytes(...parts) {
  const len = parts.reduce((a, b) => a + b.length, 0);
  const out = new Uint8Array(len);
  let p = 0;
  for (const part of parts) {
    out.set(part, p);
    p += part.length;
  }
  return out;
}

function u16le(v) {
  const b = new Uint8Array(2);
  new DataView(b.buffer).setUint16(0, v, true);
  return b;
}
function u32le(v) {
  const b = new Uint8Array(4);
  new DataView(b.buffer).setUint32(0, v, true);
  return b;
}

function buildPortableSyntheticLaq2() {
  // 1) FP32_RAW with -0.0 and signaling NaN 0x7f800001
  const tFp32 = concatBytes(
    u16le(2),
    Buffer.from('f3'),
    Uint8Array.of(1),
    u32le(2),
    Uint8Array.of(0), // ENC_FP32_RAW
    u32le(0x80000000),
    u32le(0x7f800001),
  );
  // 2) FP16_RAW with specials: -0.0 (0x8000), smallest subnormal (0x0001), +Inf (0x7c00), sNaN (0x7c01)
  const tFp16 = concatBytes(
    u16le(2),
    Buffer.from('f1'),
    Uint8Array.of(1),
    u32le(4),
    Uint8Array.of(1), // ENC_FP16_RAW
    u16le(0x8000),
    u16le(0x0001),
    u16le(0x7c00),
    u16le(0x7c01),
  );
  // 3) INT8_ROW transposed [3, 2] -> stored [2, 3]
  const tInt8 = concatBytes(
    u16le(2),
    Buffer.from('i8'),
    Uint8Array.of(2),
    u32le(3),
    u32le(2),
    Uint8Array.of(2, 1), // ENC_INT8_ROW, FLAG_TRANSPOSED
    u16le(0x3c00),
    u16le(0x3800), // scales 1.0, 0.5
    Uint8Array.of(128, 126, 127, 129, 125, 127),
  );
  // 4) LAQ2_MIXED_HAD non-byte-aligned rows [3, 5] with bits [5, 7, 5], no hadamard
  const tMixed = concatBytes(
    u16le(2),
    Buffer.from('mx'),
    Uint8Array.of(2),
    u32le(3),
    u32le(5),
    Uint8Array.of(3, 0),
    u16le(1), // ENC_LAQ2_MIXED_HAD, flags=0, blk=1
    Uint8Array.of(5, 7, 5),
    u16le(0x3c00),
    u16le(0x3c00),
    bitpackLsb([15, 16, 14, 17, 13, 15, 18, 12, 15, 20], 5),
    u16le(0x3800),
    bitpackLsb([63, 65, 61, 67, 59], 7),
  );
  return buildLaq2(Uint8Array.of(0x08, 0x09), new Uint8Array(0), new Uint8Array(0), 4, concatBytes(tFp32, tFp16, tInt8, tMixed));
}

function hasSubarray(haystack, needle) {
  outer: for (let i = 0; i <= haystack.length - needle.length; i++) {
    for (let j = 0; j < needle.length; j++) {
      if (haystack[i + j] !== needle[j]) continue outer;
    }
    return true;
  }
  return false;
}

test('LAQ2 magic, URL detection, and corruption/malformed valid-CRC guards', () => {
  assert.equal(isLaq2Bytes(new Uint8Array([0x4c, 0x41, 0x51, 0x32, 1])), true);
  assert.equal(isLaq2Bytes(new Uint8Array([0x08, 0x09, 0x12, 0x07])), false);
  assert.equal(isLaq2UrlOrPath('/models/armD.laq2'), true);
  assert.equal(isLaq2UrlOrPath('/models/armD.laq2?v=2#frag'), true);
  assert.equal(isLaq2UrlOrPath('/models/armD.onnx'), false);

  assert.throws(() => unpackLaq2ToOnnx(new Uint8Array(10)), /too short/i);
  assert.throws(() => unpackLaq2ToOnnx(new Uint8Array(32)), /magic/i);

  // Valid CRC but impossible num_tensors
  assert.throws(() => unpackLaq2ToOnnx(buildLaq2(new Uint8Array(0), new Uint8Array(0), new Uint8Array(0), 0xffffffff, new Uint8Array(0))), /num_tensors/i);

  // Valid CRC but invalid UTF-8 tensor name
  const badUtf8 = buildLaq2(
    new Uint8Array(0),
    new Uint8Array(0),
    new Uint8Array(0),
    1,
    concatBytes(u16le(2), Uint8Array.of(0xff, 0xfe), Uint8Array.of(1), u32le(1), Uint8Array.of(0), u32le(0x3f800000)),
  );
  assert.throws(() => unpackLaq2ToOnnx(badUtf8), /UTF-8/i);

  // Valid CRC but truncated mixed payload
  const truncMixed = buildLaq2(
    new Uint8Array(0),
    new Uint8Array(0),
    new Uint8Array(0),
    1,
    concatBytes(u16le(1), Buffer.from('m'), Uint8Array.of(2), u32le(2), u32le(16), Uint8Array.of(3, 2), u16le(16), Uint8Array.of(5, 6)),
  );
  assert.throws(() => unpackLaq2ToOnnx(truncMixed), /truncated/i);

  // Valid CRC but cumulative element cap exceeded (1 + 64M > 64M)
  const capOverflow = buildLaq2(
    new Uint8Array(0),
    new Uint8Array(0),
    new Uint8Array(0),
    2,
    concatBytes(
      u16le(1),
      Buffer.from('a'),
      Uint8Array.of(1),
      u32le(1),
      Uint8Array.of(0),
      u32le(0x3f800000),
      u16le(1),
      Buffer.from('b'),
      Uint8Array.of(1),
      u32le(64 * 1024 * 1024),
      Uint8Array.of(0),
    ),
  );
  assert.throws(() => unpackLaq2ToOnnx(capOverflow), /cumulative/i);
});

test('Portable LAQ2 fixture decodes all encodings, f16 specials, non-zero byteOffset, SharedArrayBuffer, and extensionless/file: loading', async () => {
  const synth = buildPortableSyntheticLaq2();
  const unpacked = unpackLaq2ToOnnx(synth);

  // Verify exact bit preservation for FP32 sNaN (0x7f800001) and FP16 sNaN (0x7c01 -> 0x7f802000) & subnormal (0x0001 -> 0x33800000)
  assert.ok(hasSubarray(unpacked, u32le(0x7f800001)), 'FP32 sNaN bits lost');
  assert.ok(hasSubarray(unpacked, u32le(0x7f802000)), 'FP16 sNaN bits quieted or lost');
  assert.ok(hasSubarray(unpacked, u32le(0x33800000)), 'FP16 smallest subnormal wrong');

  // Non-zero byteOffset Uint8Array view & ArrayBuffer & SharedArrayBuffer must decode identically
  const padded = new Uint8Array(synth.length + 17);
  padded.fill(0xaa);
  padded.set(synth, 11);
  const view = padded.subarray(11, 11 + synth.length);
  assert.deepEqual(unpackLaq2ToOnnx(view), unpacked);
  assert.deepEqual(unpackLaq2ToOnnx(synth.buffer.slice(synth.byteOffset, synth.byteOffset + synth.byteLength)), unpacked);
  if (typeof SharedArrayBuffer !== 'undefined') {
    const sab = new SharedArrayBuffer(synth.length);
    new Uint8Array(sab).set(synth);
    assert.deepEqual(unpackLaq2ToOnnx(new Uint8Array(sab)), unpacked);
  }

  // Extensionless local file, file:// URL, and explicit format option via resolveOrtModelInput
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'laq2-test-'));
  try {
    const extlessPath = path.join(tmpDir, 'model_weights_blob');
    fs.writeFileSync(extlessPath, synth);
    const resolvedExtless = await resolveOrtModelInput(extlessPath);
    assert.ok(resolvedExtless instanceof Uint8Array);
    assert.deepEqual(resolvedExtless, unpacked);

    const fileUrl = pathToFileURL(extlessPath).href;
    const resolvedFileUrl = await resolveOrtModelInput(fileUrl);
    assert.ok(resolvedFileUrl instanceof Uint8Array);
    assert.deepEqual(resolvedFileUrl, unpacked);

    // Plain .onnx file keeps path string untouched for ORT sidecar compatibility
    const plainOnnxPath = path.join(tmpDir, 'plain.onnx');
    fs.writeFileSync(plainOnnxPath, unpacked);
    assert.equal(await resolveOrtModelInput(plainOnnxPath), plainOnnxPath);
    assert.equal(await resolveOrtModelInput(extlessPath, { format: 'onnx' }), extlessPath);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('LAQ2 diagnostics measure decoded bytes and reset on plain ONNX loads', async () => {
  const bytes = buildPortableSyntheticLaq2();
  const onnx = await resolveOrtModelInput(bytes);
  const stats = getLastLaq2UnpackStats();
  assert.equal(stats.laq2Bytes, bytes.length);
  assert.equal(stats.onnxBytes, onnx.length);
  assert.equal(stats.fetchMs, 0);
  assert.ok(stats.unpackMs >= 0);
  stats.onnxBytes = 0;
  assert.equal(getLastLaq2UnpackStats().onnxBytes, onnx.length);

  const url = 'data:application/octet-stream;base64,' + Buffer.from(bytes).toString('base64');
  assert.deepEqual(await resolveOrtModelInput(url), onnx);
  const diag = await collectOrtRuntimeDiagnostics();
  assert.deepEqual(diag.laq2Unpack, getLastLaq2UnpackStats());
  assert.ok(diag.laq2Unpack.fetchMs >= 0);
  assert.equal(diag.laq2Unpack.laq2Bytes, bytes.length);
  const buffer = onnx.buffer;
  assert.equal(await resolveOrtModelInput(buffer), buffer);
  await assert.rejects(resolveOrtModelInput(onnx, { format: 'laq2' }), /magic/i);
  await resolveOrtModelInput(onnx);
  assert.equal(getLastLaq2UnpackStats(), undefined);
});

const bundles = process.env.TL2_LAQ2_DIR ?? path.resolve(import.meta.dirname, '../public/models');
// SHA-256 of ModelProto bytes from the independent Tiny Leela checkout at 03764b9.
for (const [id, name, digest] of [
  ['s4-cd400k', 's4_cd400k_laqm2_qat_1p5M', '2b0f53c8179285a5220c6f8dcd5f710ee10a150e0d4ce552fb6ee6b198b56118'],
  ['s4-armD-A', 'armD_s4A_laqm2_3p1M', 'a0777480232918b275b243ec5063b20ddd83e322a77300de3edfae4d7762f1ae'],
]) {
  const file = path.join(bundles, name + '.laq2');
  test(`${id} matches reference unpack and batched ONNX inference`, async (t) => {
    assert.ok(fs.existsSync(file), 'Missing LAQ2 parity fixture: ' + file);
    const onnx = unpackLaq2ToOnnx(fs.readFileSync(file));
    assert.equal(createHash('sha256').update(onnx).digest('hex'), digest);
    const settings = squareformerModelSettings(id);
    const baseline = await SquareFormerEvaluator.create(onnx, benchmarkMeta, settings);
    t.after(() => baseline.dispose());
    const requests = [];
    t.mock.method(globalThis, 'fetch', async (url) => {
      requests.push(url);
      return url.endsWith('.meta.json?v=1#test') ? Response.json(benchmarkMeta) : new Response(fs.readFileSync(file));
    });
    const base = 'https://localhost/laq2-models/' + name;
    const { evaluator: packed, modelId, laq2Unpack } = await createBrowserSquareformerRuntimeEvaluator({ onnx: base + '.laq2?v=1#test' });
    assert.deepEqual(requests, [base + '.meta.json?v=1#test', base + '.laq2?v=1#test']);
    assert.equal(modelId, id);
    assert.equal(laq2Unpack.laq2Bytes, fs.statSync(file).size);
    assert.equal(laq2Unpack.onnxBytes, onnx.length);
    assert.ok(laq2Unpack.fetchMs >= 0 && laq2Unpack.unpackMs >= 0);
    t.after(() => packed.dispose());
    const boards = [parseFen(START_FEN), parseFen('6k1/1Q3r2/1p4p1/p1q5/P7/8/1PP5/1K5R w - - 3 37')];
    const batch = await packed.evaluateBatch(boards);
    assert.deepEqual(batch, await baseline.evaluateBatch(boards));
    assert.equal(batch.length, 2);
    for (const result of batch) assert.ok(result.policy.size && result.wdl.every(Number.isFinite));
  });
}

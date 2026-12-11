/**
 * LookAtMyQuant 2 (LAQ2) browser/Node binary unpacker -> standard ONNX ModelProto Uint8Array.
 *
 * Zero external dependencies: decodes IEEE-754 float16 (with bit-exact NaN/subnormal parity),
 * LSB-first 4..8-bit packed rows, applies in-place orthonormal Sylvester Fast Walsh-Hadamard
 * Transform (FWHT), optionally transposes back to ONNX MatMul layout, verifies IEEE CRC-32,
 * validates UTF-8 tensor names and cumulative memory bounds, and reattaches standard ONNX
 * float32 TensorProto initializers directly into the embedded ONNX graph skeleton.
 */

export const LAQ2_MAGIC = [0x4c, 0x41, 0x51, 0x32] as const; // "LAQ2"
export const LAQ2_VERSION = 1;
const HEADER_SIZE = 28;

const ENC_FP32_RAW = 0;
const ENC_FP16_RAW = 1;
const ENC_INT8_ROW = 2;
const ENC_LAQ2_MIXED_HAD = 3;

const FLAG_TRANSPOSED = 1 << 0;
const FLAG_HADAMARD = 1 << 1;

// name_len(2) + name(0) + ndim(1) + dims[1](4) + enc(1) + payload(>=1) = 9
const MIN_TENSOR_RECORD_BYTES = 9;
const MAX_TOTAL_ELEMS = 64 * 1024 * 1024; // 64M cumulative elements (~256 MB f32)

const IS_LITTLE_ENDIAN = (() => {
  const buf = new ArrayBuffer(4);
  new DataView(buf).setUint32(0, 0x01020304, true);
  return new Uint8Array(buf)[0] === 0x04;
})();

const UTF8_DECODER = new TextDecoder('utf-8', { fatal: true });

const CRC32_TABLE = (() => {
  const tbl = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    tbl[i] = c >>> 0;
  }
  return tbl;
})();

function crc32(bytes: Uint8Array, offset: number): number {
  let crc = 0xffffffff;
  for (let i = offset; i < bytes.length; i++) {
    crc = CRC32_TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

/**
 * Exact IEEE-754 binary16 -> binary32 bit-pattern table.
 * Preserves all normal, subnormal, signed zero, infinity, and NaN payload bits identically
 * to Python NumPy `<f2 -> <f4` and Rust `f16_to_f32_bits` (without JS f64 sNaN quieting).
 */
const F16_BITS_LUT = (() => {
  const bitsLut = new Uint32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const sign = (h & 0x8000) << 16;
    const exp = (h >>> 10) & 0x1f;
    const mant = h & 0x03ff;
    let bits: number;
    if (exp === 0) {
      if (mant === 0) {
        bits = sign;
      } else {
        // Subnormal float16 -> normalized float32
        let m = mant;
        let e = 0;
        while ((m & 0x0400) === 0) {
          m <<= 1;
          e--;
        }
        m &= 0x03ff;
        bits = sign | ((127 - 14 + e) << 23) | (m << 13);
      }
    } else if (exp === 31) {
      bits = sign | 0x7f800000 | (mant << 13);
    } else {
      bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    bitsLut[h] = bits >>> 0;
  }
  return bitsLut;
})();

const F16_LUT = (() => {
  const lut = new Float32Array(65536);
  const f32View = new DataView(new ArrayBuffer(4));
  for (let h = 0; h < 65536; h++) {
    f32View.setUint32(0, F16_BITS_LUT[h], true);
    lut[h] = f32View.getFloat32(0, true);
  }
  return lut;
})();

export function isLaq2Bytes(bytes: Uint8Array): boolean {
  return bytes.length >= 4 && bytes[0] === LAQ2_MAGIC[0] && bytes[1] === LAQ2_MAGIC[1] && bytes[2] === LAQ2_MAGIC[2] && bytes[3] === LAQ2_MAGIC[3];
}

export function isLaq2UrlOrPath(path: string): boolean {
  const clean = path.split(/[?#]/, 1)[0].toLowerCase();
  return clean.endsWith('.laq2') || clean.endsWith('.laq2.br');
}

function varintLength(value: number): number {
  let v = value;
  let len = 1;
  while (v >= 0x80) {
    v = Math.floor(v / 128);
    len++;
  }
  return len;
}

function writeVarint(out: Uint8Array, offset: number, value: number): number {
  let v = value;
  let pos = offset;
  while (v >= 0x80) {
    out[pos++] = (v & 0x7f) | 0x80;
    v = Math.floor(v / 128);
  }
  out[pos++] = v & 0x7f;
  return pos;
}

function float32ToLittleEndianBytes(values: Float32Array): Uint8Array {
  if (IS_LITTLE_ENDIAN) {
    return new Uint8Array(values.buffer, values.byteOffset, values.byteLength);
  }
  const out = new Uint8Array(values.length * 4);
  const dv = new DataView(out.buffer);
  for (let i = 0; i < values.length; i++) {
    dv.setFloat32(i * 4, values[i], true);
  }
  return out;
}

function fwhtInplaceBlocks(data: Float32Array, numRows: number, cols: number, blk: number): void {
  if (blk <= 1) return;
  const invSqrt = Math.fround(1 / Math.sqrt(blk));
  const totalBlocks = (numRows * cols) / blk;
  for (let bi = 0; bi < totalBlocks; bi++) {
    const base = bi * blk;
    for (let step = 1; step < blk; step <<= 1) {
      const span = step << 1;
      for (let i = base; i < base + blk; i += span) {
        for (let j = 0; j < step; j++) {
          const a = data[i + j];
          const b = data[i + j + step];
          data[i + j] = a + b;
          data[i + j + step] = a - b;
        }
      }
    }
    for (let k = base; k < base + blk; k++) {
      data[k] = data[k] * invSqrt;
    }
  }
}

function unpackLsbBitpackedRow(
  src: Uint8Array,
  srcOffset: number,
  srcEnd: number,
  elemOffset: number,
  cols: number,
  bits: number,
  scale: number,
  qmax: number,
  dst: Float32Array,
  dstOffset: number,
): void {
  if (bits === 8) {
    const rowByteBase = srcOffset + elemOffset;
    for (let c = 0; c < cols; c++) {
      dst[dstOffset + c] = (src[rowByteBase + c] - qmax) * scale;
    }
    return;
  }
  const mask = (1 << bits) - 1;
  let bitPos = elemOffset * bits;
  for (let c = 0; c < cols; c++) {
    const byteIdx = srcOffset + Math.floor(bitPos / 8);
    const bitOff = bitPos & 7;
    const lo = src[byteIdx];
    const hi = byteIdx + 1 < srcEnd ? src[byteIdx + 1] : 0;
    const u = ((lo | (hi << 8)) >>> bitOff) & mask;
    dst[dstOffset + c] = (u - qmax) * scale;
    bitPos += bits;
  }
}

function transposeInto(src: Float32Array, rows: number, cols: number): Float32Array {
  const dst = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const rBase = r * cols;
    for (let c = 0; c < cols; c++) {
      dst[c * rows + r] = src[rBase + c];
    }
  }
  return dst;
}

interface DecodedTensor {
  nameBytes: Uint8Array;
  dims: number[];
  rawLeBytes: Uint8Array;
  protoLen: number;
}

function tensorProtoByteLength(nameLen: number, dims: number[], rawBytesLen: number): number {
  let len = 0;
  for (let i = 0; i < dims.length; i++) {
    len += 1 + varintLength(dims[i]); // field 1: dims
  }
  len += 2; // field 2: data_type = 1 (FLOAT)
  len += 1 + varintLength(nameLen) + nameLen; // field 8: name
  len += 1 + varintLength(rawBytesLen) + rawBytesLen; // field 9: raw_data
  return len;
}

function writeTensorProto(out: Uint8Array, offset: number, tensor: DecodedTensor): number {
  let pos = offset;
  for (let i = 0; i < tensor.dims.length; i++) {
    out[pos++] = 0x08;
    pos = writeVarint(out, pos, tensor.dims[i]);
  }
  out[pos++] = 0x10;
  out[pos++] = 0x01;
  out[pos++] = 0x42;
  pos = writeVarint(out, pos, tensor.nameBytes.length);
  out.set(tensor.nameBytes, pos);
  pos += tensor.nameBytes.length;

  out[pos++] = 0x4a;
  pos = writeVarint(out, pos, tensor.rawLeBytes.length);
  out.set(tensor.rawLeBytes, pos);
  pos += tensor.rawLeBytes.length;
  return pos;
}

export function unpackLaq2ToOnnx(input: Uint8Array | ArrayBuffer): Uint8Array {
  let bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  // Snapshot SharedArrayBuffer-backed views before CRC verification to prevent TOCTOU races.
  if (typeof SharedArrayBuffer !== 'undefined' && bytes.buffer instanceof SharedArrayBuffer) {
    bytes = bytes.slice();
  }
  if (bytes.length < HEADER_SIZE) {
    throw new Error(`LAQ2 buffer too short (${bytes.length} < ${HEADER_SIZE})`);
  }
  if (!isLaq2Bytes(bytes)) {
    throw new Error('Invalid LAQ2 magic header');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = view.getUint16(4, true);
  if (version !== LAQ2_VERSION) {
    throw new Error(`Unsupported LAQ2 version: ${version}`);
  }
  const headerFlags = view.getUint16(6, true);
  if (headerFlags !== 0) {
    throw new Error(`Unsupported LAQ2 header flags: ${headerFlags}`);
  }
  const preLen = view.getUint32(8, true);
  const skelLen = view.getUint32(12, true);
  const sufLen = view.getUint32(16, true);
  const numTensors = view.getUint32(20, true);
  const expectedCrc = view.getUint32(24, true);

  const actualCrc = crc32(bytes, HEADER_SIZE);
  if (actualCrc !== expectedCrc) {
    throw new Error(`LAQ2 CRC-32 mismatch: expected 0x${expectedCrc.toString(16).padStart(8, '0')}, got 0x${actualCrc.toString(16).padStart(8, '0')}`);
  }

  let pos = HEADER_SIZE;
  const skelEnd = pos + preLen + skelLen + sufLen;
  if (!Number.isSafeInteger(skelEnd) || skelEnd > bytes.length) {
    throw new Error('Truncated LAQ2 skeleton section');
  }
  const modelPrefix = bytes.subarray(pos, pos + preLen);
  pos += preLen;
  const graphSkeleton = bytes.subarray(pos, pos + skelLen);
  pos += skelLen;
  const modelSuffix = bytes.subarray(pos, pos + sufLen);
  pos += sufLen;

  const maxPossibleTensors = Math.floor((bytes.length - pos) / MIN_TENSOR_RECORD_BYTES);
  if (numTensors > maxPossibleTensors) {
    throw new Error(`LAQ2 num_tensors (${numTensors}) exceeds maximum possible for payload (${maxPossibleTensors})`);
  }

  const decoded: DecodedTensor[] = [];
  let extraGraphBytes = 0;
  let cumulativeElems = 0;

  for (let ti = 0; ti < numTensors; ti++) {
    if (pos + 2 > bytes.length) throw new Error(`LAQ2 truncated at tensor ${ti} name_len`);
    const nameLen = view.getUint16(pos, true);
    pos += 2;
    if (pos + nameLen + 1 > bytes.length) throw new Error(`LAQ2 truncated at tensor ${ti} name`);
    const nameBytes = bytes.subarray(pos, pos + nameLen);
    try {
      UTF8_DECODER.decode(nameBytes);
    } catch {
      throw new Error(`LAQ2 invalid UTF-8 tensor name at index ${ti}`);
    }
    pos += nameLen;
    const ndim = bytes[pos++];
    if (ndim < 1 || ndim > 8 || pos + ndim * 4 + 1 > bytes.length) {
      throw new Error(`LAQ2 invalid ndim ${ndim} at tensor ${ti}`);
    }
    const dims: number[] = new Array(ndim);
    let totalElems = 1;
    for (let d = 0; d < ndim; d++) {
      const dim = view.getUint32(pos, true);
      pos += 4;
      if (dim === 0) throw new Error(`LAQ2 zero dimension at tensor ${ti}`);
      totalElems *= dim;
      if (!Number.isSafeInteger(totalElems) || totalElems > MAX_TOTAL_ELEMS) {
        throw new Error(`LAQ2 tensor ${ti} exceeds element cap (${totalElems})`);
      }
      dims[d] = dim;
    }
    cumulativeElems += totalElems;
    if (!Number.isSafeInteger(cumulativeElems) || cumulativeElems > MAX_TOTAL_ELEMS) {
      throw new Error(`LAQ2 cumulative elements (${cumulativeElems}) exceed cap (${MAX_TOTAL_ELEMS})`);
    }

    const enc = bytes[pos++];
    let rawLeBytes: Uint8Array;

    if (enc === ENC_FP32_RAW) {
      const nbytes = totalElems * 4;
      if (pos + nbytes > bytes.length) throw new Error(`LAQ2 truncated FP32 tensor ${ti}`);
      // Preserve exact IEEE-754 little-endian bit patterns verbatim (including signaling NaNs).
      rawLeBytes = bytes.subarray(pos, pos + nbytes);
      pos += nbytes;
    } else if (enc === ENC_FP16_RAW) {
      const nbytes = totalElems * 2;
      if (pos + nbytes > bytes.length) throw new Error(`LAQ2 truncated FP16 tensor ${ti}`);
      rawLeBytes = new Uint8Array(totalElems * 4);
      const outView = new DataView(rawLeBytes.buffer);
      for (let i = 0; i < totalElems; i++) {
        const h = view.getUint16(pos + i * 2, true);
        outView.setUint32(i * 4, F16_BITS_LUT[h], true);
      }
      pos += nbytes;
    } else if (enc === ENC_INT8_ROW) {
      if (pos + 1 > bytes.length) throw new Error(`LAQ2 truncated INT8 flags at tensor ${ti}`);
      const tflags = bytes[pos++];
      if ((tflags & ~FLAG_TRANSPOSED) !== 0) throw new Error(`LAQ2 unsupported INT8 flags ${tflags} at tensor ${ti}`);
      const transposed = (tflags & FLAG_TRANSPOSED) !== 0;
      if (transposed && ndim !== 2) throw new Error(`LAQ2 transposed INT8 requires ndim=2 at tensor ${ti}`);
      const rCnt = transposed ? dims[1] : dims[0];
      const cCnt = transposed ? dims[0] : totalElems / dims[0];
      const scBytes = rCnt * 2;
      const uBytes = rCnt * cCnt;
      if (pos + scBytes + uBytes > bytes.length) throw new Error(`LAQ2 truncated INT8 payload at tensor ${ti}`);
      const mat = new Float32Array(totalElems);
      const uBase = pos + scBytes;
      for (let r = 0; r < rCnt; r++) {
        const scale = F16_LUT[view.getUint16(pos + r * 2, true)];
        const rowOff = r * cCnt;
        for (let c = 0; c < cCnt; c++) {
          mat[rowOff + c] = (bytes[uBase + rowOff + c] - 127) * scale;
        }
      }
      pos = uBase + uBytes;
      const values = transposed ? transposeInto(mat, rCnt, cCnt) : mat;
      rawLeBytes = float32ToLittleEndianBytes(values);
    } else if (enc === ENC_LAQ2_MIXED_HAD) {
      if (pos + 3 > bytes.length) throw new Error(`LAQ2 truncated mixed header at tensor ${ti}`);
      const tflags = bytes[pos++];
      const blk = view.getUint16(pos, true);
      pos += 2;
      if ((tflags & ~(FLAG_TRANSPOSED | FLAG_HADAMARD)) !== 0) {
        throw new Error(`LAQ2 unsupported mixed flags ${tflags} at tensor ${ti}`);
      }
      const transposed = (tflags & FLAG_TRANSPOSED) !== 0;
      const hadamard = (tflags & FLAG_HADAMARD) !== 0;
      if (transposed && ndim !== 2) throw new Error(`LAQ2 transposed mixed requires ndim=2 at tensor ${ti}`);
      const rCnt = transposed ? dims[1] : dims[0];
      const cCnt = transposed ? dims[0] : totalElems / dims[0];
      if (hadamard && (blk === 0 || (blk & (blk - 1)) !== 0 || cCnt % blk !== 0)) {
        throw new Error(`LAQ2 invalid Hadamard block ${blk} for cols ${cCnt} at tensor ${ti}`);
      }
      if (pos + rCnt > bytes.length) throw new Error(`LAQ2 truncated row_bits at tensor ${ti}`);
      const rowBits = bytes.subarray(pos, pos + rCnt);
      pos += rCnt;

      const bitCounts = [0, 0, 0, 0, 0]; // b = 4,5,6,7,8
      for (let r = 0; r < rCnt; r++) {
        const b = rowBits[r];
        if (b < 4 || b > 8) throw new Error(`LAQ2 invalid row_bits ${b} at tensor ${ti}`);
        bitCounts[b - 4]++;
      }

      // Preflight all 5 bit-group lengths before allocating output arrays.
      const groupScBytes = [0, 0, 0, 0, 0];
      const groupPackBytes = [0, 0, 0, 0, 0];
      let neededBytes = 0;
      for (let bi = 0; bi < 5; bi++) {
        const k = bitCounts[bi];
        if (k === 0) continue;
        const b = bi + 4;
        const scBytes = k * 2;
        const packBytes = Math.ceil((k * cCnt * b) / 8);
        groupScBytes[bi] = scBytes;
        groupPackBytes[bi] = packBytes;
        neededBytes += scBytes + packBytes;
      }
      if (!Number.isSafeInteger(neededBytes) || pos + neededBytes > bytes.length) {
        throw new Error(`LAQ2 truncated mixed-bit payload at tensor ${ti}`);
      }

      const mat = new Float32Array(totalElems);
      for (let bi = 0; bi < 5; bi++) {
        const k = bitCounts[bi];
        if (k === 0) continue;
        const b = bi + 4;
        const scOffset = pos;
        const packOffset = pos + groupScBytes[bi];
        const packEnd = packOffset + groupPackBytes[bi];
        const sub = new Float32Array(k * cCnt);
        const qmax = (1 << (b - 1)) - 1;
        for (let localR = 0; localR < k; localR++) {
          const scale = F16_LUT[view.getUint16(scOffset + localR * 2, true)];
          unpackLsbBitpackedRow(bytes, packOffset, packEnd, localR * cCnt, cCnt, b, scale, qmax, sub, localR * cCnt);
        }
        pos = packEnd;
        if (hadamard) {
          fwhtInplaceBlocks(sub, k, cCnt, blk);
        }
        let localR = 0;
        for (let r = 0; r < rCnt; r++) {
          if (rowBits[r] === b) {
            mat.set(sub.subarray(localR * cCnt, (localR + 1) * cCnt), r * cCnt);
            localR++;
          }
        }
      }
      const values = transposed ? transposeInto(mat, rCnt, cCnt) : mat;
      rawLeBytes = float32ToLittleEndianBytes(values);
    } else {
      throw new Error(`LAQ2 unknown encoding ${enc} at tensor ${ti}`);
    }

    const protoLen = tensorProtoByteLength(nameBytes.length, dims, rawLeBytes.byteLength);
    extraGraphBytes += 1 + varintLength(protoLen) + protoLen;
    if (!Number.isSafeInteger(extraGraphBytes)) {
      throw new Error('LAQ2 output graph size overflow');
    }
    decoded.push({ nameBytes, dims, rawLeBytes, protoLen });
  }

  if (pos !== bytes.length) {
    throw new Error(`LAQ2 trailing unconsumed bytes: ${bytes.length - pos}`);
  }

  const graphLen = graphSkeleton.length + extraGraphBytes;
  const totalOutLen = modelPrefix.length + 1 + varintLength(graphLen) + graphLen + modelSuffix.length;
  if (!Number.isSafeInteger(graphLen) || !Number.isSafeInteger(totalOutLen)) {
    throw new Error('LAQ2 output ONNX size overflow');
  }
  const out = new Uint8Array(totalOutLen);
  let outPos = 0;
  out.set(modelPrefix, outPos);
  outPos += modelPrefix.length;
  out[outPos++] = 0x3a; // ModelProto field 7: graph
  outPos = writeVarint(out, outPos, graphLen);
  out.set(graphSkeleton, outPos);
  outPos += graphSkeleton.length;
  for (let i = 0; i < decoded.length; i++) {
    const t = decoded[i];
    out[outPos++] = 0x2a; // GraphProto field 5: initializer
    outPos = writeVarint(out, outPos, t.protoLen);
    outPos = writeTensorProto(out, outPos, t);
  }
  out.set(modelSuffix, outPos);
  outPos += modelSuffix.length;
  if (outPos !== totalOutLen) {
    throw new Error(`LAQ2 internal length mismatch (${outPos} !== ${totalOutLen})`);
  }
  return out;
}

import assert from 'node:assert/strict';
import test from 'node:test';
import { boundedIntValue, initialLc0Runtime, lc0RuntimeLabel, normalizeLc0Runtime } from '../src/lc0/browserLc0Runtime.ts';

test('LC0 browser runtime aliases normalize to ORT ONNX across surfaces', () => {
  assert.equal(normalizeLc0Runtime('onnx'), 'onnx');
  assert.equal(normalizeLc0Runtime('lc0web'), 'onnx');
  assert.equal(normalizeLc0Runtime('wgsl'), 'onnx');
  assert.equal(normalizeLc0Runtime('tvmjs-webgpu'), 'onnx');
  assert.equal(normalizeLc0Runtime('unknown'), 'onnx');
  assert.equal(lc0RuntimeLabel('onnx'), 'ORT ONNX');
});

test('LC0 browser runtime query settings share bounded parsing', () => {
  assert.equal(initialLc0Runtime(new URLSearchParams('runtime=onnx')), 'onnx');
  assert.equal(boundedIntValue('99', 8, 1, 32), 32);
  assert.equal(boundedIntValue('0', 8, 1, 64), 1);
  assert.equal(boundedIntValue('bad', 8, 1, 64), 8);
});

import assert from 'node:assert/strict';
import test from 'node:test';
import { centipawnModelIdForUrls, parseBrowserRuntimeSelector, S4FIX_V_EMA_MODEL_ID, squareformerModelSettings } from '../src/nn/runtimeRegistry.ts';

test('runtime selector parses known aliases consistently', () => {
  assert.equal(parseBrowserRuntimeSelector(''), 'auto');
  assert.equal(parseBrowserRuntimeSelector('ort'), 'ort');
  assert.equal(parseBrowserRuntimeSelector('onnx'), 'ort');
  for (const value of ['tvmjs', 'tvmjs-webgpu', 'webgpu-tvmjs', 'compiled-webgpu']) {
    assert.equal(parseBrowserRuntimeSelector(value), 'tvmjs-webgpu');
  }
  for (const value of ['custom-webgpu', 'tvm-hybrid', 'hybrid']) {
    assert.equal(parseBrowserRuntimeSelector(value), 'custom-webgpu');
  }
});

test('s4fix uses model-scoped temperature and native history', () => {
  assert.deepEqual(squareformerModelSettings(S4FIX_V_EMA_MODEL_ID), { policyTemperature: 2, nativeHistory: true });
  assert.deepEqual(squareformerModelSettings('unregistered'), { policyTemperature: 1, nativeHistory: false });
});

test('centipawnModelIdForUrls matches exact underscore and hyphen s4fix aliases', () => {
  assert.equal(centipawnModelIdForUrls('/models/s4fix_v_ema.onnx', '/models/s4fix_v_ema.meta.json'), S4FIX_V_EMA_MODEL_ID);
  assert.equal(centipawnModelIdForUrls('/models/s4fix-v-ema.onnx'), S4FIX_V_EMA_MODEL_ID);
  assert.equal(centipawnModelIdForUrls('/models/s4fix-v_ema-tuned.onnx'), null);
  assert.equal(centipawnModelIdForUrls('/models/unregistered.onnx', '/models/unregistered.meta.json'), null);
});

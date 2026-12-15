import assert from 'node:assert/strict';
import test from 'node:test';
import { centipawnAssets } from '../src/lc0/centipawnAssets.ts';
import {
  centipawnModelIdForUrls,
  modelMetaUrl,
  parseBrowserRuntimeSelector,
  S4FIX_V_EMA_MODEL_ID,
  squareformerModelSettings,
} from '../src/nn/runtimeRegistry.ts';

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

test('Centipawn page and Arena seat selectors retain native history and temperature', () => {
  const params = new URLSearchParams('centipawnModelId=s4-armD-A');
  assert.equal(centipawnAssets().onnx, '/models/s4_cd400k_laqm2_qat_1p5M.laq2');
  assert.equal(centipawnAssets().modelId, 's4-cd400k');
  assert.equal(centipawnAssets(params).modelId, 's4-armD-A');
  for (const [id, file] of [
    ['s4-cd400k', 's4_cd400k_laqm2_qat_1p5M.laq2'],
    ['s4-armD-A', 'armD_s4A_laqm2_3p1M.laq2'],
    ['s4fix-v-ema', 's4fix_v_ema.onnx'],
  ]) {
    const seat = centipawnAssets(params, id);
    assert.equal(seat.modelId, id);
    assert.ok(seat.onnx.endsWith('/models/' + file));
    assert.equal(centipawnModelIdForUrls(file + '?other=s4fix_v_ema.onnx'), id);
    assert.deepEqual(squareformerModelSettings(id), { policyTemperature: 2, nativeHistory: true });
  }
  assert.equal(centipawnModelIdForUrls('custom.laq2#s4_cd400k'), null);
});

test('Centipawn derives metadata from only the URL path and honors explicit sidecars', () => {
  for (const suffix of ['onnx', 'laq2', 'LAQ2.BR']) {
    const path = '/laq2-models/s4_cd400k_ptq8had.';
    const query = '?name=foo.onnx&sig=%2B#bar.laq2';
    const model = path + suffix + query;
    assert.equal(modelMetaUrl(model), path + 'meta.json' + query);
    const params = new URLSearchParams({ centipawnModel: model });
    assert.deepEqual(centipawnAssets(params), { modelId: 's4-cd400k', onnx: model, meta: path + 'meta.json' + query });
    params.set('centipawnMeta', '/models/s4fix_v_ema.meta.json');
    assert.equal(centipawnAssets(params).meta, params.get('centipawnMeta'));
    assert.equal(centipawnAssets(params).modelId, 's4-cd400k');
  }
  assert.throws(() => modelMetaUrl('/weights?f=.laq2'), /metadata/);
  for (const path of ['/models/../other/a.laq2', '//host/models/a.laq2'])
    assert.deepEqual(centipawnAssets(new URLSearchParams({ centipawnModel: path })), centipawnAssets());
});

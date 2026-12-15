import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { createBrowserSquareformerRuntimeEvaluator } from '../src/nn/browserRuntimeEvaluator.ts';
import { S4FIX_V_EMA_MODEL_ID } from '../src/nn/runtimeRegistry.ts';
import { SquareFormerEvaluator } from '../src/nn/squareformerEvaluator.ts';

test('s4fix always loads via ORT SquareFormer, even for legacy compiled runtime selectors', async (t) => {
  const meta = JSON.parse(readFileSync('public/models/s4fix_v_ema.meta.json'));
  const evaluator = { evaluate: async () => ({ policy: new Map(), wdl: [0, 1, 0] }) };
  t.mock.method(globalThis, 'fetch', async () => ({ ok: true, json: async () => meta }));
  let verified = true;
  t.mock.method(SquareFormerEvaluator, 'create', async (_url, _meta, settings, loadOptions) => {
    assert.deepEqual(settings, { policyTemperature: 2, nativeHistory: true });
    assert.equal(loadOptions.verifiedCentipawn, verified);
    return evaluator;
  });
  for (const runtime of ['auto', 'ort', 'tvmjs', 'custom-webgpu']) {
    const loaded = await createBrowserSquareformerRuntimeEvaluator(
      {
        modelId: 'stale-model-id',
        onnx: '/models/s4fix_v_ema.onnx',
        meta: '/models/s4fix_v_ema.meta.json',
      },
      { runtime },
    );
    assert.equal(loaded.modelId, S4FIX_V_EMA_MODEL_ID, 'model URL takes precedence over stale model id');
    assert.equal(loaded.evaluator, evaluator);
    assert.match(loaded.resolvedRuntime, /ort$/);
    if (runtime === 'tvmjs' || runtime === 'custom-webgpu') assert.match(loaded.fallbackReason, /ORT-only/);
    else assert.equal(loaded.fallbackReason, undefined);
  }
  const aliased = await createBrowserSquareformerRuntimeEvaluator(
    {
      modelId: 'stale-model-id',
      onnx: '/models/%734fix_v_ema.onnx?v=1',
      meta: '/models/custom.meta.json',
    },
    { runtime: 'ort' },
  );
  assert.equal(aliased.modelId, S4FIX_V_EMA_MODEL_ID, 'the normalized artifact identity takes precedence over unrelated metadata or stale model IDs');
  for (const [id, file] of [
    ['s4-cd400k', 's4_cd400k_laqm2_qat_1p5M.laq2'],
    ['s4-armD-A', 'armD_s4A_laqm2_3p1M.laq2'],
  ]) {
    const shippedLaq2 = await createBrowserSquareformerRuntimeEvaluator(
      { modelId: 'stale-model-id', onnx: `/models/${file}`, meta: `/models/${file.replace('.laq2', '.meta.json')}` },
      { runtime: 'ort' },
    );
    assert.equal(shippedLaq2.modelId, id, `${id} keeps its own pinned model ID`);
  }
  assert.equal(
    (readFileSync(new URL('../src/nn/browserRuntimeEvaluator.ts', import.meta.url), 'utf8').match(/SquareFormerEvaluator\.create\s*\(/g) ?? []).length,
    1,
    'all direct and fallback ORT routes must share the verified factory',
  );
  verified = false;
  const research = await createBrowserSquareformerRuntimeEvaluator(
    {
      modelId: S4FIX_V_EMA_MODEL_ID,
      onnx: '/models/custom.onnx',
      meta: '/models/s4fix_v_ema.meta.json',
    },
    { runtime: 'ort' },
  );
  assert.equal(research.evaluator, evaluator, 'default metadata does not make an explicit custom ONNX the pinned artifact');
});

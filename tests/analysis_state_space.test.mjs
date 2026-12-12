import assert from 'node:assert/strict';
import test from 'node:test';
import { analysisOperationId, initialAnalysisRunState, transitionAnalysis } from '../src/lc0/analysisRunState.ts';

// The reducer only compares IDs for equality. Assume fresh, unique positive IDs,
// strictly increasing setting revisions and callbacks carrying their original
// owner. Quotient away the numbers and opaque payloads. Keep every flag read by
// the reducer, including whether the preparing owner's revision is still current.
function key(s) {
  const x = s.execution;
  return JSON.stringify([
    s.visible,
    [...s.modes].sort(),
    s.wanted?.force ?? null,
    s.maintenance.reloadLc0,
    s.maintenance.disposeUnused,
    x.tag,
    x.intent?.force ?? null,
    x.owner?.preparationRevision === s.revision,
    x.maintenance?.reloadLc0,
    x.maintenance?.disposeUnused,
  ]);
}
function events(s, id) {
  const x = s.execution;
  const intent = { requestId: id, force: false };
  const stale = { runId: -1, preparationRevision: -1 };
  const owner = x.owner ?? stale;
  const operationId = analysisOperationId(x) ?? -1;
  const choices = [
    { type: 'DISPOSE' },
    { type: 'DROP_REQUEST' },
    { type: 'DEBOUNCE_FIRED', ticket: x.ticket ?? -1 },
    { type: 'DEBOUNCE_FIRED', ticket: -1 },
    { type: 'SETTLED', operationId: -1 },
    { type: 'NEEDS_BACKEND', owner },
    { type: 'NEEDS_BACKEND', owner: stale },
    { type: 'PREPARED', owner, revision: owner.preparationRevision, snapshot: {} },
    { type: 'PREPARED', owner: stale, revision: -1, snapshot: {} },
    { type: 'BACKEND_STARTED', operationId: id, intent: null },
  ];
  for (const mode of ['review', 'retry', 'critical'])
    choices.push({ type: 'MODE_ENTER', mode }, { type: 'MODE_EXIT', mode, resume: false }, { type: 'MODE_EXIT', mode, resume: true });
  for (const force of [true, false]) {
    const request = { ...intent, force };
    choices.push(
      { type: 'STOP', preserveMaintenance: force },
      { type: 'BACKEND_STARTED', operationId: id, intent: request },
      { type: 'SETTLED', operationId, failed: force },
    );
    for (const visible of [true, false]) {
      choices.push({ type: 'REQUEST', intent: request, delayMs: visible ? 10 : 0 }, { type: 'VISIBILITY', visible, resumeSearch: force });
      for (const reloadLc0 of [true, false])
        for (const disposeUnused of [true, false])
          choices.push({ type: 'SETTINGS_CHANGED', intent: request, request: visible, revision: s.revision + 1, maintenance: { reloadLc0, disposeUnused } });
    }
  }
  return choices;
}

test('all reachable scheduler states enforce ownership, cancellation, suspension and disposal', (t) => {
  const queue = [{ state: initialAnalysisRunState(), path: [] }];
  const seen = new Set([key(queue[0].state)]);
  let edges = 0;
  for (const { state, path } of queue) {
    const nextId = path.length + 1;
    for (const e of events(state, nextId)) {
      edges++;
      const { state: after, effects } = transitionAnalysis(state, { ...e, nextId });
      const check = (ok, msg) => {
        if (!ok) assert.fail(msg + ' ' + JSON.stringify([...path, e]));
      };
      if (state.execution.tag === 'disposed' || e.operationId === -1 || e.ticket === -1 || e.owner?.runId === -1)
        check(after === state && !effects.length, 'stale callback or disposal');
      for (const effect of effects) {
        if (effect.type === 'cancel')
          check(state.execution.tag !== 'cancelling' && effect.operationId === analysisOperationId(state.execution), 'duplicate or wrong cancellation');
        if (effect.type === 'search') {
          check(
            state.execution.tag === 'preparing' && effect.owner.runId === state.execution.owner.runId && effect.owner.preparationRevision === state.revision,
            'stale search',
          );
          check(!state.wanted && !state.maintenance.reloadLc0 && !state.maintenance.disposeUnused, 'superseded search');
        }
      }
      if (['scheduled', 'preparing', 'running'].includes(after.execution.tag)) check(after.visible && !after.modes.length, 'hidden or blocked admission');
      const k = key(after);
      if (!seen.has(k)) {
        seen.add(k);
        queue.push({ state: after, path: [...path, e] });
      }
    }
  }
  t.diagnostic(`${seen.size} abstract states, ${edges} transitions`);
});

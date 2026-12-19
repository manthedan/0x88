import assert from 'node:assert/strict';
import test from 'node:test';
import { createCentipawnEvaluatorCache } from '../src/lc0/centipawnEvaluatorCache.ts';
import { awaitEngineRetirements, hasEngineRetirements } from '../src/lc0/engineRetirement.ts';
import { ExclusiveQueue } from '../src/lc0/exclusiveQueue.ts';

const drain = () => new Promise((resolve) => setImmediate(resolve));

// Every abort deadline up to the bound, or never. Each task yields once.
// Count the actual invocations rather than predicting promise scheduling.
test('an aborted waiter never enters the queue body, even in the turn handoff', async (t) => {
  const limit = process.env.EXHAUSTIVE ? 14 : 5;
  let schedules = 0;
  for (let size = 1; size <= 3; size++) {
    for (let code = 0; code < (limit + 2) ** size; code++) {
      const deadlines = Array.from({ length: size }, (_, i) => Math.floor(code / (limit + 2) ** i) % (limit + 2));
      for (let failures = 0; failures < 2 ** size; failures++) {
        const trace = JSON.stringify({ deadlines, failures });
        const queue = new ExclusiveQueue();
        const controllers = deadlines.map(() => new AbortController());
        let active = 0;
        const started = [],
          finished = [],
          late = [];
        const tasks = controllers.map(({ signal }, i) =>
          queue.run(async () => {
            if (signal.aborted) late.push(i);
            started.push(i);
            active++;
            const overlap = active;
            await Promise.resolve();
            active--;
            finished.push(i);
            if (overlap !== 1) throw Error('overlap');
            if (failures & (1 << i)) throw Error('task failure');
            return i;
          }, signal),
        );
        const done = Promise.allSettled(tasks);
        for (let tick = 0; tick <= limit; tick++) {
          controllers.forEach((c, i) => {
            if (deadlines[i] === tick) c.abort();
          });
          await Promise.resolve();
        }
        let settled = false;
        void Promise.all([queue.idle(), done]).then(() => {
          settled = true;
        });
        await drain();
        assert.ok(settled, 'stalled ' + trace);
        assert.deepEqual(late, [], trace);
        assert.deepEqual(started, [...new Set(started)].sort(), trace);
        assert.deepEqual(finished, started, trace);
        (await done).forEach((r, i) => {
          if (started.includes(i)) {
            if (failures & (1 << i)) assert.equal(r.reason?.message, 'task failure', trace);
            else assert.equal(r.value, i, trace);
          } else {
            assert.ok(controllers[i].signal.aborted, trace);
            assert.equal(r.reason?.name, 'AbortError', trace);
          }
        });
        schedules++;
      }
    }
  }
  t.diagnostic(schedules + ' queue schedules');
});

test('native evaluator ownership survives replacement, late resolution and failed admission', async (t) => {
  t.mock.method(console, 'info', () => {});
  const request = { spec: { onnx: 'test' }, options: {}, label: 'test', maxEntries: 1 };
  let schedules = 0;
  for (const admission of ['accept', 'inactive', 'throws']) {
    for (const removal of ['none', 'clear', 'retain']) {
      for (const outcome of ['loaded', 'rejected']) {
        for (let ticks = 0; ticks <= 8; ticks++) {
          const trace = JSON.stringify({ admission, removal, outcome, ticks });
          let releases = 0,
            replacements = 0,
            calls = 0;
          const pending = Promise.withResolvers();
          const cache = createCentipawnEvaluatorCache(() =>
            ++calls === 1
              ? pending.promise
              : Promise.resolve({
                  evaluator: {
                    destroy() {
                      replacements++;
                    },
                  },
                }),
          );
          const load = cache.get('a', request, () => {
            if (admission === 'throws') throw Error('admission failed');
            return admission === 'accept';
          });
          const result = Promise.allSettled([load]);
          await drain();
          if (outcome === 'loaded')
            pending.resolve({
              evaluator: {
                dispose: async () => {
                  await Promise.resolve();
                  releases++;
                },
              },
            });
          else pending.reject(Error('load failed'));
          for (let i = 0; i < ticks; i++) await Promise.resolve();
          if (removal === 'clear') cache.clear();
          if (removal === 'retain') cache.retain(new Set());
          let replaced;
          if (removal !== 'none') replaced = cache.get('a', request, () => true);
          await drain();
          const [r] = await result;
          if (removal === 'none') {
            const admitted = admission === 'accept' && outcome === 'loaded';
            assert.equal(r.status, admitted ? 'fulfilled' : 'rejected', trace);
            assert.equal(cache.has('a'), admitted, trace);
            if (outcome === 'loaded' && admission === 'throws') assert.equal(r.reason.message, 'admission failed', trace);
          } else {
            assert.equal(
              cache.get('a', request, () => true),
              replaced,
              trace,
            );
            assert.equal(replacements, 0, trace);
          }
          cache.clear();
          cache.clear();
          await awaitEngineRetirements();
          assert.equal(releases, Number(outcome === 'loaded'), trace);
          assert.equal(replacements, Number(!!replaced), trace);
          assert.ok(!hasEngineRetirements(), trace);
          schedules++;
        }
      }
    }
  }
  t.diagnostic(schedules + ' evaluator schedules');
});

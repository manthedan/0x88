import assert from 'node:assert/strict';
import test from 'node:test';
import { arenaOpeningPairs } from '../src/lc0/arenaResults.ts';
import { EngineResourceBroker } from '../src/lc0/resourceBroker.ts';
import { buildSchedule, TournamentStandings, tournamentPairings } from '../src/lc0/tournament.ts';

test('bounded leases conserve CPU slots even with duplicate engine ids and dial changes', async (t) => {
  let cases = 0;
  for (const hardwareConcurrency of [1, 2, 3, 4, 6, 8, 16])
    for (const dial of ['eco', 'balanced', 'max'])
      for (const cap of [1, 2, 3])
        for (const ids of [
          ['a', 'b', 'a'],
          ['a', 'a', 'a'],
          ['b', 'b', 'a'],
        ]) {
          const broker = new EngineResourceBroker({
            policy: 'bounded',
            dial,
            maxConcurrentCpu: cap,
            environment: () => ({ hardwareConcurrency, crossOriginIsolated: true }),
          });
          broker.register('a', { resourceClass: 'cpu', maxThreads: 32 });
          broker.register('b', { resourceClass: 'cpu', maxThreads: 1 });
          const pending = ids.map((engineId) => broker.acquire({ engineId }));
          const verify = () => {
            const { activeLeases, cpuBudget } = broker.snapshot();
            assert.ok(activeLeases.length <= cap);
            assert.ok(
              activeLeases.reduce((sum, l) => sum + l.threads, 0) <= cpuBudget,
              JSON.stringify({ hardwareConcurrency, dial, cap, ids, activeLeases, cpuBudget }),
            );
          };
          verify();
          broker.setDial('max');
          verify();
          for (const request of pending) {
            assert.ok(broker.snapshot().activeLeases.length);
            const lease = await request;
            assert.ok(lease.threads > 0);
            lease.release();
            lease.release();
            verify();
          }
          assert.equal(broker.snapshot().queuedEngineIds.length + broker.snapshot().activeLeases.length, 0);
          cases++;
        }
  t.diagnostic(`${cases} broker scenarios`);
});

test('color swaps, duplicate opening names, tails and reverse completion preserve points for every Arena mode', (t) => {
  let cases = 0;
  for (const mode of ['match', 'round-robin', 'gauntlet'])
    for (let size = 2; size <= 8; size++)
      for (const slots of [1, 2, 4])
        for (let games = 1; games <= 20; games++) {
          const ids = Array.from({ length: size }, (_, i) => String(i));
          const pairings = tournamentPairings(mode, ids);
          const expected = mode === 'match' ? 1 : mode === 'gauntlet' ? size - 1 : (size * (size - 1)) / 2;
          assert.equal(pairings.length, expected);
          const schedule = buildSchedule(pairings, Array(slots).fill('duplicate'), games);
          const table = new TournamentStandings(ids.map((id) => ({ id, name: id })));
          const results = schedule
            .map(({ whiteId, blackId }, scheduleIndex) => {
              const result = ['1-0', '1/2-1/2', '0-1'][scheduleIndex % 3];
              table.record(whiteId, blackId, result);
              return { scheduleIndex, result };
            })
            .reverse();
          const pairs = arenaOpeningPairs(schedule, results);
          assert.equal(pairs.length, expected * slots * Math.ceil(games / 2));
          assert.equal(table.totalGames(), expected * slots * games);
          assert.equal(
            table.table().reduce((n, r) => n + r.points, 0),
            schedule.length,
          );
          const points = new Map();
          for (const pair of pairs) {
            const [one, two] = pair.indices.map((i) => schedule[i]);
            if (two) {
              assert.equal(one.whiteId, two.blackId);
              assert.equal(one.blackId, two.whiteId);
              assert.equal(one.openingIndex, two.openingIndex);
            } else assert.equal(pair.round * 2, games + 1);
            for (const [i, id] of [pair.a, pair.b].entries()) points.set(id, (points.get(id) ?? 0) + pair.points[i]);
          }
          for (const row of table.table()) assert.equal(row.points, points.get(row.id) ?? 0);
          cases++;
        }
  t.diagnostic(`${cases} schedules`);
});

test('a dial reduction cannot revoke a running lease or let a queued request bypass the cap', async () => {
  const b = new EngineResourceBroker({
    policy: 'bounded',
    dial: 'max',
    maxConcurrentCpu: 3,
    environment: () => ({ hardwareConcurrency: 8, crossOriginIsolated: true }),
  });
  b.register('first', { resourceClass: 'cpu', maxThreads: 8 });
  const first = await b.acquire({ engineId: 'first' });
  b.setDial('eco');
  b.register('waiting', { resourceClass: 'cpu', maxThreads: 8 });
  const next = b.acquire({ engineId: 'waiting' });
  assert.equal(first.threads, 7);
  assert.deepEqual(b.snapshot().queuedEngineIds, ['waiting']);
  first.release();
  const second = await next;
  assert.ok(second.threads <= 4);
  second.release();
});

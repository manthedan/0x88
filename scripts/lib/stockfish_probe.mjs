import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { createInterface } from 'node:readline';
import { moveToUci } from '../../src/chess/moveCodec.ts';
import { legalMoves } from '../../src/chess/movegen.ts';
import { createPvPreview } from '../../src/lc0/analysisPv.ts';
import { uciPositionCommand } from '../../src/lc0/browserUciEngine.ts';
import { GameTree } from '../../src/lc0/gameTree.ts';

export const liteSingle = createRequire(import.meta.url)('stockfish').findEngine('lite-single');
export function probePositions() {
  return ['fen_only', 'history'].flatMap((group) =>
    JSON.parse(readFileSync(new URL('../../fixtures/lc0/' + group + '.json', import.meta.url), 'utf8')).map((entry) => {
      const { id, moves = [] } = entry;
      const tree = new GameTree(entry.startFen ?? entry.fen);
      for (const move of moves) assert.ok(tree.addUci(move), id);
      assert.equal(tree.current.fen, entry.finalFen ?? entry.fen, id);
      return { group, id, fen: tree.current.fen, command: uciPositionCommand(tree.root.fen, moves), legal: legalMoves(tree.currentBoard()).map(moveToUci) };
    }),
  );
}

// A single local engine instance. Every pair starts from a cleared hash.
// Only call with a trusted local single-threaded Stockfish.js build.
export async function probeStockfish(positions, depths, script = liteSingle) {
  const child = spawn(process.execPath, [script], { stdio: ['pipe', 'pipe', 'inherit'] });
  let failure;
  child.on('error', (error) => {
    failure = error;
  });
  child.stdin.on('error', (error) => {
    failure = error;
  });
  const lines = createInterface({ input: child.stdout })[Symbol.asyncIterator]();
  const closed = new Promise((resolve) => child.once('close', resolve));
  const deadline = setTimeout(() => child.kill('SIGKILL'), 60000);
  function send(command) {
    child.stdin.write(command + '\n');
  }
  async function until(prefix, onLine) {
    for (;;) {
      const { value, done } = await lines.next();
      if (done) throw failure ?? Error('Stockfish exited before ' + prefix);
      if (value.startsWith(prefix)) return value;
      onLine?.(value);
    }
  }
  const results = [];
  try {
    send('uci');
    await until('uciok');
    send('setoption name Threads value 1');
    send('setoption name Hash value 16');
    for (const { id, fen, command, legal } of positions)
      for (const depth of depths) {
        assert.ok(Number.isInteger(depth) && depth > 0 && depth <= 16);
        send('ucinewgame');
        send('isready');
        await until('readyok');
        send(command);
        send('go depth ' + depth);
        let score, nodes, pv;
        const best = (
          await until('bestmove ', (line) => {
            if (!line.startsWith('info depth ' + depth + ' ') || !line.includes(' pv ')) return;
            score = line.match(/ score ((?:cp|mate) -?\d+) /)?.[1];
            nodes = Number(line.match(/ nodes (\d+)/)?.[1]);
            pv = line.split(' pv ')[1].trim().split(/\s+/);
          })
        ).split(' ')[1];
        assert.ok(legal.includes(best), id + ' illegal ' + best);
        assert.ok(score && nodes > 0 && pv?.[0] === best, id + ' incomplete depth ' + depth);
        assert.ok(!createPvPreview(fen, pv).truncated, id + ' illegal continuation');
        results.push({ id, depth, best, score, nodes, pv });
      }
    child.stdin.end('quit\n');
    assert.equal(await closed, 0, 'unclean engine exit');
    return results;
  } finally {
    clearTimeout(deadline);
    if (child.exitCode === null) child.kill();
  }
}

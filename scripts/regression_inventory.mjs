/** Triage candidates, never infer test coverage from a co-changed filename.
 * Usage: node scripts/regression_inventory.mjs [revision] > inventory.json */
import { execFileSync } from 'node:child_process';

const git = (...args) => execFileSync('git', args, { encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 }).trim();
if (git('rev-parse', '--is-shallow-repository') === 'true') throw Error('Full history required. Run from a non-shallow clone.');
const ref = git('rev-parse', '--verify', '--end-of-options', (process.argv[2] ?? 'HEAD') + '^{commit}');
const testPath = (path) => path.startsWith('tests/') && path.endsWith('.test.mjs');
const present = new Set(git('ls-tree', '-r', '--name-only', ref, '--', 'tests').split('\n').filter(testPath));
const commits = git('log', '--no-renames', '--name-only', '--format=%x1e%H %P%x09%s', ref).split('\x1e').filter(Boolean);
const records = commits.map((entry) => {
  const [head, ...files] = entry.trim().split('\n');
  const [rev, subject] = head.split('\t');
  const [sha, ...parents] = rev.split(' ');
  const paths = files.filter(Boolean);
  return {
    sha,
    subject,
    merge: parents.length > 1,
    candidate: /fix|bug|avoid|prevent|repair|incorrect|regression|correct|race|guard|stale|crash|leak/i.test(subject),
    sources: paths.filter((p) => !testPath(p)),
    testsAtCommit: paths.filter(testPath),
    survivingTestPaths: paths.filter((p) => present.has(p)),
  };
});
const candidates = records.filter((r) => r.candidate && !r.merge);
console.error(
  JSON.stringify({
    ref,
    count: records.length,
    nonMerge: records.filter((r) => !r.merge).length,
    candidates: candidates.length,
    noSurvivingTestPath: candidates.filter((r) => !r.survivingTestPaths.length).length,
  }),
);
console.log(JSON.stringify(records, null, 2));

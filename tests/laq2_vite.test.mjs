import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { request } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { brotliCompressSync } from 'node:zlib';
import { createServer, preview } from 'vite';
import { laq2Plugin } from '../vite.laq2.ts';

// Keep encoded traversal segments and compressed response bytes intact.
function get(port, path, encoding = '', method = 'GET') {
  return new Promise((resolve, reject) => {
    request({ host: '127.0.0.1', port, path, method, headers: { 'Accept-Encoding': encoding } }, (res) => {
      const chunks = [];
      res.on('data', (chunk) => chunks.push(chunk));
      res.on('end', () => resolve({ status: res.statusCode, headers: res.headers, body: Buffer.concat(chunks) }));
      res.on('error', reject);
    })
      .on('error', reject)
      .end();
  });
}

for (const mode of ['dev', 'preview']) {
  test(`Vite ${mode} negotiates LAQ2 and confines model files to their mounts`, async (t) => {
    const root = mkdtempSync(join(tmpdir(), 'tl2-vite-'));
    const external = join(root, 'bundles');
    const original = process.env.TL2_LAQ2_DIR;
    process.env.TL2_LAQ2_DIR = external;
    t.after(() => {
      if (original === undefined) delete process.env.TL2_LAQ2_DIR;
      else process.env.TL2_LAQ2_DIR = original;
      rmSync(root, { recursive: true, force: true });
    });
    const assets = join(root, mode === 'dev' ? 'static' : 'dist');
    mkdirSync(assets);
    mkdirSync(external);
    symlinkSync(external, join(assets, 'models'), 'dir');
    const bytes = Buffer.from('LAQ2 fixture');
    const compressed = brotliCompressSync(bytes);
    writeFileSync(join(external, 'a.laq2'), bytes);
    writeFileSync(join(external, 'a.laq2.br'), compressed);
    writeFileSync(join(external, 'a.meta.json'), '{}');
    writeFileSync(join(external, 'only.laq2.br'), compressed);
    writeFileSync(join(assets, 'plain.laq2'), bytes);
    writeFileSync(join(root, 'private.laq2'), 'private');
    symlinkSync(join(root, 'private.laq2'), join(external, 'escape.laq2'));
    symlinkSync(join(root, 'private.laq2'), join(external, 'escape.laq2.br'));

    const listen = { host: '127.0.0.1', port: 0 };
    const config = { root, configFile: false, publicDir: 'static', plugins: [laq2Plugin()], server: listen, preview: listen, logLevel: 'silent' };
    const server = mode === 'dev' ? await (await createServer(config)).listen() : await preview(config);
    try {
      const { port } = server.httpServer.address();
      for (const prefix of ['/models/', '/laq2-models/']) {
        const br = await get(port, prefix + 'a.laq2?v=2', 'gzip, BR;q=0.8');
        assert.equal(br.status, 200);
        assert.equal(br.headers['content-encoding'], 'br');
        assert.equal(br.headers['content-type'], 'application/octet-stream');
        assert.match(br.headers.vary, /Accept-Encoding/i);
        assert.deepEqual(br.body, compressed);
        const plain = await get(port, prefix + 'a.laq2', 'gzip, br;q=0');
        assert.equal(plain.headers['content-encoding'], undefined);
        assert.match(plain.headers.vary, /Accept-Encoding/i);
        assert.deepEqual(plain.body, bytes);
        assert.equal((await get(port, prefix + 'escape.laq2', 'br')).status, 404);
        assert.equal((await get(port, prefix + '%2e%2e%2fprivate.laq2')).status, 403);
      }
      assert.equal((await get(port, '/plain.laq2', 'br')).headers['content-type'], 'application/octet-stream');
      assert.equal((await get(port, '/laq2-models/a.meta.json')).body.toString(), '{}');
      const meta = '/laq2-models/s4_cd400k_laqm2_qat_1p5M.meta.json';
      assert.equal(JSON.parse((await get(port, meta)).body).onnx_dynamic_batch, true);
      writeFileSync(join(external, 's4_cd400k_laqm2_qat_1p5M.meta.json'), '{}');
      assert.equal((await get(port, meta)).body.toString(), '{}');
      assert.equal((await get(port, '/laq2-models/missing.meta.json')).status, 404);
      assert.equal((await get(port, '/laq2-models/only.laq2')).status, 404);
      assert.deepEqual((await get(port, '/laq2-models/only.laq2', 'br')).body, compressed);
      const head = await get(port, '/laq2-models/a.laq2.br', 'br', 'HEAD');
      assert.equal(head.headers['content-encoding'], 'br');
      assert.equal(Number(head.headers['content-length']), compressed.length);
      assert.equal(head.body.length, 0);
      assert.equal((await get(port, '/laq2-models/a.laq2.br')).status, 406);
    } finally {
      await server.close();
    }
  });
}

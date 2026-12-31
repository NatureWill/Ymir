import { expect, test } from 'bun:test';
import { lstat, mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { build } from '../src/host/build';
import { localManifest, root, workcellDir } from '../src/host/local';
import { serve } from '../src/host/serve';

test('a disposable build serves linked assets with fresh indexes and no encoded copies', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'ymir-build-'));
  try {
    await build(directory, { precompress: false, linkWorkcell: true });
    const spec = await localManifest();
    const library = spec.libraries[0].packageSha256;
    for (const name of ['workcell', 'installation', 'stations', 'libraries']) {
      const path = join(directory, 'workcell', name + '.json');
      expect((await lstat(path)).isFile()).toBe(true);
      expect(await Bun.file(path).json()).toBeTruthy();
    }
    for (const path of [
      'mujoco.wasm',
      'workcell/' + spec.partsFile,
      'workcell/' + spec.visualsFile,
      `workcell/${library}/objects`,
      `workcell/${library}/licenses`,
    ]) expect((await lstat(join(directory, path))).isSymbolicLink()).toBe(true);
    expect(Array.from(new Bun.Glob('**/*.{gz,zst}').scanSync(directory))).toEqual([]);
    const server = serve(0, directory);
    try {
      for (const [path, source] of [
        ['mujoco.wasm', join(root, 'node_modules/@mujoco/mujoco/mujoco.wasm')],
        [`workcell/${library}/objects/blue_block.bin`, join(workcellDir, library, 'objects/blue_block.bin')],
        [`workcell/${library}/licenses/objects.json`, join(workcellDir, library, 'licenses/objects.json')],
      ]) {
        const url = new URL(path, server.url);
        const response = await fetch(url, { headers: { 'Accept-Encoding': 'gzip, zstd' } });
        expect(response.status).toBe(200);
        expect(response.headers.get('Content-Encoding')).toBeNull();
        expect(Buffer.from(await response.bytes()).equals(await Bun.file(source).bytes())).toBe(true);
        const headers = { 'If-None-Match': response.headers.get('ETag')! };
        expect((await fetch(url, { headers })).status).toBe(304);
      }
    } finally {
      await server.stop(true);
    }
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

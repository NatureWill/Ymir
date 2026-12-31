import { cp, lstat, mkdir, rename, rm, symlink, utimes } from 'node:fs/promises';
import { basename, dirname, resolve } from 'node:path';
import { loadHostExtensions } from './cli-registry';
import { localManifest, root, workcellDir, workcellProfile } from './local';
import { profileAsset } from './workcell-profile';
import { readWorkcell, withLibraries } from '../sim/contract';

export const dist = resolve(root, 'dist');
// The files of a workcell profile's decorative housing and of the look of its work surface, by the asset's name.
export const housingFiles = (asset: string) => [`${asset}-shell.json`, `${asset}-shell.bin`, `${asset}-chest-logo.png`];
export const lookFiles = (look: string) => ['color', 'roughness', 'normal'].map((map) => `${look}_${map}.jpg`);

export interface BuildOptions {
  precompress?: boolean;
  linkWorkcell?: boolean;
}

export async function build(directory = dist, { precompress: compress = true, linkWorkcell = false }: BuildOptions = {}) {
  await loadHostExtensions();
  const profile = workcellProfile(),
    installation = profile.installation;
  const spec = await localManifest();
  await mkdir(directory, { recursive: true });
  const sources = ['app.ts', 'worker.ts'].map((name) => resolve(root, 'src/web', name));
  // The module YMIR_WORKBENCH names runs first in the page and in the worker. A program that embeds the simulator adds
  // there what it adds on the host, its rules and teachers, and what the workbench shows of them: the tasks it
  // lists, how it presents their rules, and their strings.
  const extension = Bun.env.YMIR_WORKBENCH && JSON.stringify(resolve(Bun.env.YMIR_WORKBENCH));
  // Each bundle then starts from an entry held in memory, which imports the module and then the bundle's own source.
  const extended =
    extension &&
    Object.fromEntries(
      sources.map((source) => [
        resolve(root, 'src/web/extended', basename(source)),
        `import ${extension};\nimport ${JSON.stringify(source)};\n`,
      ])
    );
  const result = await Bun.build({
    entrypoints: extended ? Object.keys(extended) : sources,
    ...(extended && { files: extended }),
    outdir: directory,
    naming: '[name].[ext]',
    target: 'browser',
    format: 'esm',
    minify: true,
    // The worker offers the libraries the host offers.
    define: { 'process.env.YMIR_LIBRARIES': JSON.stringify(Bun.env.YMIR_LIBRARIES ?? '') },
  });
  if (!result.success) throw new Error(result.logs.map(String).join('\n'));
  const assets: [string, string][] = [
    ['src/web/index.html', 'index.html'],
    ['src/web/style.css', 'style.css'],
    ['node_modules/@mujoco/mujoco/mujoco.js', 'mujoco.js'],
    ['node_modules/@mujoco/mujoco/mujoco.wasm', 'mujoco.wasm'],
    ['node_modules/ghostty-web/dist/ghostty-vt.wasm', 'ghostty-vt.wasm'],
    ['node_modules/ghostty-web/LICENSE', 'licenses/ghostty-web.txt'],
    ['node_modules/three/LICENSE', 'licenses/three.txt'],
    ['node_modules/ajv/LICENSE', 'licenses/ajv.txt'],
    ['node_modules/@fontsource-variable/geist/LICENSE', 'licenses/geist.txt'],
    ['node_modules/@fontsource-variable/geist/files/geist-latin-wght-normal.woff2', 'fonts/geist.woff2'],
  ];
  // What the profile dresses the workbench in, each with its notice where it has one: the operator view's decorative
  // housing, unless the profile turns it off, and the look of the work surface, which every view draws.
  const dress = (folder: string, names: string[]) => {
    for (const name of [...names, 'UPSTREAM.md']) {
      const file = profileAsset(profile, `${folder}/${name}`);
      if (file) assets.push([file, `${folder}/${name}`]);
      else if (name !== 'UPSTREAM.md') throw new Error(`The workcell profile ${profile.name} names a missing ${folder}/${name}`);
    }
  };
  const { housing, tableLook } = installation;
  if (housing && housing.mode !== 'off' && housing.asset) dress('housing', housingFiles(housing.asset));
  if (tableLook) dress('looks', lookFiles(tableLook));
  // Every prepared library, so that a recording replays on the one it ran on: its manifest, parts and notices.
  const libraries = await Bun.file(resolve(workcellDir, 'libraries.json')).json();
  for await (const path of new Bun.Glob('libraries/*.json').scan(workcellDir)) {
    const library = await Bun.file(resolve(workcellDir, path)).json();
    const partsEntry: [string, string] = library.partsFile
      ? [resolve(workcellDir, library.partsFile), 'workcell/' + library.partsFile]
      : [resolve(workcellDir, library.packageSha256, 'objects'), 'workcell/' + library.packageSha256 + '/objects'];
    assets.push(
      [resolve(workcellDir, path), 'workcell/' + path],
      partsEntry,
      [resolve(workcellDir, library.packageSha256, 'licenses'), 'workcell/' + library.packageSha256 + '/licenses']
    );
  }
  const packages = new Set<string>();
  for await (const path of new Bun.Glob('manifests/*/*.json').scan(workcellDir)) {
    const from = resolve(workcellDir, path);
    const manifest = await Bun.file(from).json();
    // Skip stale manifests whose workcell id or station does not belong to the active installation.
    if (
      'objects' in manifest ||
      manifest.id !== installation.id ||
      !Object.hasOwn(installation.stations, manifest.station?.id)
    )
      continue;
    let stored;
    try {
      stored = readWorkcell(withLibraries(manifest, [libraries[installation.library]]), installation);
    } catch (error) {
      // A package another version of the contract prepared, which this one cannot replay. The active one must read.
      if (manifest.packageSha256 === spec.packageSha256) throw error;
      continue;
    }
    assets.push([from, 'workcell/' + path]);
    if (packages.has(stored.packageSha256)) continue;
    packages.add(stored.packageSha256);
    // The browser composes its scenes from the parts and never receives the compiled model.
    assets.push(
      [resolve(workcellDir, stored.visualsFile), 'workcell/' + stored.visualsFile],
      [resolve(workcellDir, stored.partsFile), 'workcell/' + stored.partsFile],
      [
        resolve(workcellDir, stored.packageSha256, 'licenses'),
        'workcell/' + stored.packageSha256 + '/licenses',
      ]
    );
  }
  const training = resolve(workcellDir, 'training-geometry.json');
  if (await Bun.file(training).exists()) assets.push([training, 'workcell/training-geometry.json']);
  assets.push(['node_modules/@msgpack/msgpack/LICENSE', 'licenses/msgpack.txt']);
  const link = linkWorkcell && resolve(directory) !== dist;
  // Copied files keep their source times, so the server's ETags survive a rebuild.
  for (const [from, to] of assets) {
    const source = resolve(root, from);
    const target = resolve(directory, to);
    // Only link immutable payloads in disposable builds. Never write through a previous build's links.
    if (/\.(bin|wasm|mjb)$|\/(objects|licenses)$/.test(to)) {
      if (link) {
        await mkdir(dirname(target), { recursive: true });
        await rm(target, { recursive: true, force: true });
        await symlink(source, target);
        continue;
      }
      if ((await lstat(target, { throwIfNoEntry: false }))?.isSymbolicLink()) await rm(target);
    }
    await cp(source, target, { recursive: true, preserveTimestamps: true });
  }
  if (compress)
    await Promise.all(
      ['app.js', 'worker.js', ...assets.map(([, to]) => to)]
        .filter((to) => /\.(mjb|bin|wasm|js)$/.test(to))
        .map((to) => precompress(resolve(directory, to)))
    );
  // The default station's workcell, and the installation the page and its worker read in place of the profile.
  for (const [name, value] of [
    ['workcell.json', spec],
    ['installation.json', { profile: profile.name, ...installation }],
  ] as const) {
    const index = resolve(directory, 'workcell', name);
    const temporary = index + '.' + crypto.randomUUID() + '.tmp';
    await Bun.write(temporary, JSON.stringify(value) + '\n');
    await rename(temporary, index);
  }
  // The indexes of the prepared stations and libraries, each replaced whole.
  for (const name of ['stations.json', 'libraries.json']) {
    const target = resolve(directory, 'workcell', name);
    const staging = target + '.' + crypto.randomUUID() + '.tmp';
    await cp(resolve(workcellDir, name), staging);
    await rename(staging, target);
  }
}
// Encoded copies for serve to answer with Content-Encoding. Each keeps its source's time, so a rebuild
// reuses it until the source changes.
async function precompress(path: string) {
  const source = Bun.file(path),
    time = new Date(source.lastModified);
  const encoders: [string, (bytes: Uint8Array<ArrayBuffer>) => Promise<Uint8Array> | Uint8Array][] = [
    ['.zst', (bytes) => Bun.zstdCompress(bytes, { level: 19 })],
    ['.gz', (bytes) => Bun.gzipSync(bytes, { level: 6 })],
  ];
  for (const [suffix, encode] of encoders) {
    const target = Bun.file(path + suffix);
    if ((await target.exists()) && target.lastModified === source.lastModified) continue;
    const temporary = path + suffix + '.' + crypto.randomUUID() + '.tmp';
    await Bun.write(temporary, await encode(await source.bytes()));
    await utimes(temporary, time, time);
    await rename(temporary, path + suffix);
  }
}
if (import.meta.main) {
  await build();
  console.log(JSON.stringify({ directory: dist }));
}

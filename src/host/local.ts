import { dirname, resolve } from 'node:path';
import { mkdir, link, unlink } from 'node:fs/promises';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import loadMuJoCo from '@mujoco/mujoco';
import {
  defaultStation,
  readStation,
  readStationManifest,
  readWorkcell,
  recordedManifestPaths,
  withLibraries,
  type Installation,
  type Workcell,
} from '../sim/contract';
import { Physics, type PartsSource } from '../physics/mujoco';
import { resolveScene, type SceneGround, type SceneLoader } from '../sim/scene';
import { builtinScenes, readSceneFile } from '../task/task';
import { resolveWorkcellProfile, type WorkcellProfile } from './workcell-profile';

export const root = fileURLToPath(new URL('../../', import.meta.url));
// Where the prepared packages are: artifacts/workcell, or the directory YMIR_WORKCELL_DIR names for a program that
// embeds the simulator and prepares the packages and its libraries elsewhere.
export const workcellDir = resolve(root, process.env.YMIR_WORKCELL_DIR ?? 'artifacts/workcell');
let active: WorkcellProfile | undefined;
// The active workcell profile: the one YMIR_WORKCELL_PROFILE names, or the repository's default. It is read on first
// use, after a program has registered what its profile names and set where its profiles are.
export function workcellProfile(): WorkcellProfile {
  return (active ??= resolveWorkcellProfile());
}
// The installation of the active workcell profile.
export function installation(): Installation {
  return workcellProfile().installation;
}
const readScene = (path: string) => readSceneFile(JSON.parse(readFileSync(path, 'utf8')));
// Looks a scene up for a reference made from `directory`: the name of one of the repository's scenes, or the path of
// a scene file.
export function sceneLoader(directory: string): SceneLoader {
  return (reference) => {
    const named = builtinScenes();
    if (Object.hasOwn(named, reference)) return { scene: named[reference], load: sceneLoader(directory) };
    const path = resolve(directory, reference);
    if (!/\.json$/.test(reference) || !existsSync(path)) return undefined;
    return { scene: readScene(path), load: sceneLoader(dirname(path)) };
  };
}
// The workcell of a prepared station. `added` names the libraries a program adds after the installation's, which
// YMIR_LIBRARIES lists separated by colons.
export async function localManifest(
  station = defaultStation(installation()),
  added = (Bun.env.YMIR_LIBRARIES ?? '').split(':').filter(Boolean)
) {
  const profile = workcellProfile();
  readStation(station, profile.installation);
  const index = Bun.file(resolve(workcellDir, 'stations.json'));
  const registry = (await index.exists()) ? await index.json() : {};
  // The packages were prepared from one profile, which they name.
  const prepared = Bun.file(resolve(workcellDir, 'profile.json'));
  const from = (await prepared.exists()) ? ((await prepared.json()) as { name?: string }).name : undefined;
  if (!Object.hasOwn(registry, station) || (from !== undefined && from !== profile.name))
    throw new Error(`Prepare the workcell profile ${profile.name} with bun run prepare:workcell`);
  const libraries = Bun.file(resolve(workcellDir, 'libraries.json'));
  return readStationManifest(
    registry,
    station,
    profile.installation,
    (await libraries.exists()) ? await libraries.json() : {},
    added
  );
}
export async function localReplayManifest(input: unknown) {
  const paths = recordedManifestPaths(input, installation()),
    file = Bun.file(resolve(workcellDir, paths.manifest)),
    libraries = paths.libraries.map((path) => Bun.file(resolve(workcellDir, path)));
  if (!(await file.exists()) || !(await Promise.all(libraries.map((library) => library.exists()))).every(Boolean))
    throw new Error('The exact workcell package and object libraries for this recording are not installed');
  return readWorkcell(
    withLibraries(await file.json(), await Promise.all(libraries.map((library) => library.json()))),
    installation()
  );
}
// The fixed part of the scene the installation stands in.
export function groundOf(): SceneGround {
  const { scene } = installation(),
    found = sceneLoader(root)(scene);
  if (!found) throw new Error(`Missing the scene ${scene} of the installation`);
  return resolveScene(found.scene, found.load);
}
export async function localPhysics(spec: Workcell) {
  const mj = await loadMuJoCo({ print: console.error, printErr: console.error });
  const file = (path: string) => Bun.file(resolve(workcellDir, path)).bytes();
  const source: PartsSource = {
    read: (path) => file(path),
    readSync: (path, expected) => {
      const bytes = new Uint8Array(readFileSync(resolve(workcellDir, path)));
      const actual = new Bun.CryptoHasher('sha256').update(bytes).digest('hex');
      if (actual !== expected) throw new Error('Object library checksum mismatch');
      return bytes;
    },
  };
  return Physics.compose(mj, spec, await file(spec.partsFile), source, groundOf());
}
export async function saveNew(path: string, content: string | Uint8Array) {
  await mkdir(dirname(resolve(path)), { recursive: true });
  const temp = `${path}.${crypto.randomUUID()}.tmp`;
  try {
    await Bun.write(temp, content);
    await link(temp, path);
  } finally {
    await unlink(temp).catch(() => {});
  }
}

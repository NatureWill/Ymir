import { existsSync, readFileSync, statSync } from 'node:fs';
import { dirname, isAbsolute, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { InputError, isObject, readInstallation, type Installation } from '../sim/contract';

const root = fileURLToPath(new URL('../../', import.meta.url));
// The repository's workcell profiles, one directory each with a profile.json, and the file that names the default.
const workcells = resolve(root, 'workcells');

// A workcell profile as a host reads it: what stands in for one robot installation as data. scripts/prepare_workcell.py
// reads the same file to build the packages, and checks the rest of it there.
export interface WorkcellProfile {
  name: string;
  // The profile.json and its directory, which the paths in it start from.
  path: string;
  directory: string;
  installation: Installation;
}
// Where a profile is looked up by its name: the directories YMIR_WORKCELL_PROFILES_DIR lists, separated by colons,
// then the repository's own.
export function workcellProfileDirectories(): string[] {
  const stated = (process.env.YMIR_WORKCELL_PROFILES_DIR ?? '').split(':').filter(Boolean);
  return [...stated.map((directory) => resolve(directory)), workcells];
}
// The profile.json a name or a path states. Without one it is the profile YMIR_WORKCELL_PROFILE names, or the
// repository's default. A name is looked up in the profile directories, and a path may name the profile's directory.
export function workcellProfilePath(reference?: string): string {
  const stated =
    reference ||
    process.env.YMIR_WORKCELL_PROFILE ||
    (JSON.parse(readFileSync(resolve(workcells, 'default.json'), 'utf8')) as { profile: string }).profile;
  if (stated.includes('/') || stated.endsWith('.json')) {
    const path = isAbsolute(stated) ? stated : resolve(stated);
    const file = existsSync(path) && statSync(path).isDirectory() ? resolve(path, 'profile.json') : path;
    if (!existsSync(file)) throw new InputError('/workcell', `Missing workcell profile ${file}`);
    return file;
  }
  const directories = workcellProfileDirectories();
  for (const directory of directories) {
    const file = resolve(directory, stated, 'profile.json');
    if (existsSync(file)) return file;
  }
  throw new InputError('/workcell', `Unknown workcell profile ${stated}. Searched ${directories.join(', ')}`);
}
// The profile a name or a path states, or the active one: its installation, checked as a host loads one. A station's
// controller must be a registered profile, so a program registers its own before the first call.
export function resolveWorkcellProfile(reference?: string): WorkcellProfile {
  const path = workcellProfilePath(reference),
    directory = dirname(path);
  const profile: unknown = JSON.parse(readFileSync(path, 'utf8'));
  if (!isObject(profile) || typeof profile.name !== 'string')
    throw new InputError('/workcell', `Invalid workcell profile ${path}`);
  // The stations are stated in the profile, or in a file beside it.
  const stations =
    typeof profile.stations === 'string'
      ? JSON.parse(readFileSync(resolve(directory, profile.stations), 'utf8'))
      : profile.stations;
  const keys = ['defaultStation', 'defaultGloveGrip', 'tableLook', 'housing', 'trainingGeometrySha256'];
  return {
    name: profile.name,
    path,
    directory,
    installation: readInstallation({
      id: profile.id,
      archiveSha256: profile.archiveSha256,
      scene: profile.scene,
      library: profile.library,
      stations,
      ...Object.fromEntries(keys.flatMap((key) => (profile[key] === undefined ? [] : [[key, profile[key]]]))),
    }),
  };
}
// A file a profile names by a path that starts from its own directory or from the repository's assets: the first of
// the two that holds it.
export function profileAsset(profile: WorkcellProfile, path: string): string | undefined {
  return [resolve(profile.directory, path), resolve(root, 'assets', path)].find((file) => existsSync(file));
}

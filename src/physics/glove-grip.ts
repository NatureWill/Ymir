import { canonical, InputError, isObject, type Vec3 } from '../sim/contract';
import { defaultBackend } from './backend';

// A glove whose surface grips more than the package's hands: the sliding, torsional and rolling friction of the hand
// geoms that touch objects, the contact dimensions that use all three, and the solver's passes against slip.
export interface GloveGrip {
  friction: Vec3;
  condim: 6;
  noslipIterations: 2;
}
const gripOf = (friction: Vec3): GloveGrip => ({ friction, condim: 6, noslipIterations: 2 });
// Chosen, not measured on a glove.
const presets: Record<string, Vec3 | undefined> = {
  off: undefined,
  default: undefined,
  none: undefined,
  high: [1.8, 0.03, 0.003],
  strong: [2.2, 0.035, 0.004],
};
const validFriction = (v: unknown): v is Vec3 =>
  Array.isArray(v) && v.length === 3 && v.every((x) => Number.isFinite(x) && x > 0);
// The grip an option names, or nothing where the hands keep the package's friction.
export function parseGloveGrip(text: string | undefined): GloveGrip | undefined {
  if (text === undefined) return undefined;
  const name = text.trim().toLowerCase();
  if (Object.hasOwn(presets, name)) return presets[name] && gripOf([...presets[name]]);
  const friction = name.split(',').map(Number);
  if (!validFriction(friction))
    throw new InputError('/glove-grip', 'Choose off, high, strong or three positive numbers SLIDE,TORSION,ROLL');
  return gripOf(friction);
}
// The grip of a command, the page included: the one its option names, and without the option the workcell profile's
// default on the default engine, which is the high preset where the profile states none. Only that engine applies a
// grip, so a command that names another engine for any of its episodes leaves the hands the package's friction on
// all of them, where the engines stay comparable. An episode opened without a grip, or a recording that names none,
// has none.
export function chooseGloveGrip(
  text: string | undefined,
  engines: readonly string[] = [],
  preset = 'high'
): GloveGrip | undefined {
  return parseGloveGrip(text ?? (engines.every((engine) => engine === defaultBackend) ? preset : 'off'));
}
// The grip a recording ran with.
export function readGloveGrip(value: unknown): GloveGrip {
  if (!isObject(value) || !validFriction(value.friction) || canonical(value) !== canonical(gripOf(value.friction)))
    throw new InputError('/gloveGrip', 'Unsupported recorded glove grip');
  return gripOf(value.friction);
}
// Only the default engine applies a grip. The others compile the package's friction in a process of their own.
export function checkGripEngine(grip: GloveGrip | undefined, engine: string) {
  if (grip && engine !== defaultBackend)
    throw new InputError('/glove-grip', `${engine} does not support a glove grip. Use ${defaultBackend}`);
}

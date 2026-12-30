import type { Physics } from '../physics/mujoco';
import type { ExposeOptions } from '../policy/remote-policy/run';
import type { Look } from '../render/layout';
import type { Workcell } from '../sim/contract';
import { isPolicyRendererName, type PolicyRendererName } from '../sim/recording';
import type { WorkcellProfile } from './workcell-profile';

// Renderers a program adds beside the workbench's Three.js view. An offline renderer draws a recording after the
// fact, and a policy renderer draws what a remote policy sees while an episode runs on the host. The simulator
// carries none of its own: `sim render` and `sim run --renderer` offer what is registered here.

// What `sim render` passes to an offline renderer beside the recording.
export interface OfflineRenderOptions {
  // A new directory or file for what the renderer writes.
  out?: string;
  width?: number;
  height?: number;
  // The camera to draw from, as the renderer names its cameras.
  view?: string;
  // The look of the scene's surfaces, by name.
  look?: string;
  // The other options of the command line, as it stated them.
  [option: string]: unknown;
}
export interface OfflineRendererSpec {
  // Draws a recording and resolves with what the command prints.
  render: (recordingPath: string, opts: OfflineRenderOptions) => Promise<unknown>;
  // What `sim renderer inspect` reports of the renderer: its build and the device it draws on.
  inspect?: () => Promise<unknown>;
}
// Rows of 8-bit RGB, first row first.
export interface RenderedImage {
  camera?: string;
  width: number;
  height: number;
  pixels: Uint8Array;
}
// A policy renderer at work on one workcell.
export interface PolicyRendererClient {
  // What a session trace names as the renderer of its frames: the renderer's id and its build.
  readonly renderer: PolicyRendererName;
  // Draws the policy's observation of the world as it stands at this tick: the head view, or the composite
  // observation where the options ask for it.
  expose(world: Physics, options?: ExposeOptions): Promise<RenderedImage>;
  close(): Promise<void>;
}
// What a policy renderer is made for.
export interface PolicyRendererContext {
  spec: Workcell;
  profile: WorkcellProfile;
  // The look the run names, or none for the renderer's own.
  look?: string;
}
export interface PolicyRendererSpec {
  create: (context: PolicyRendererContext) => Promise<PolicyRendererClient>;
}
// Gives the look a name states for a workcell profile, or nothing for a name it does not know.
export type LookResolver = (name: string, profile: WorkcellProfile) => Look | undefined | Promise<Look | undefined>;

const rendererId = /^[a-z][a-z0-9-]{0,31}$/;
const offline = new Map<string, OfflineRendererSpec>(),
  policy = new Map<string, PolicyRendererSpec>(),
  resolvers: LookResolver[] = [];
function checked(id: string) {
  if (!rendererId.test(id)) throw new Error(`Invalid renderer id ${id}`);
  return id;
}
// Adds an offline renderer under the name `sim render --renderer` selects it with, or replaces the one of that name.
export function registerOfflineRenderer(id: string, spec: OfflineRendererSpec): void {
  offline.set(checked(id), spec);
}
// Adds a policy renderer under the name `sim run --renderer` selects it with, or replaces the one of that name.
export function registerPolicyRenderer(id: string, spec: PolicyRendererSpec): void {
  policy.set(checked(id), spec);
}
// Adds a source of looks. The resolver registered last is asked first.
export function registerLookResolver(resolver: LookResolver): void {
  resolvers.unshift(resolver);
}
export function offlineRenderers(): string[] {
  return [...offline.keys()];
}
export function policyRenderers(): string[] {
  return [...policy.keys()];
}
export function getOfflineRenderer(id: string): OfflineRendererSpec | undefined {
  return offline.get(id);
}
export function getPolicyRenderer(id: string): PolicyRendererSpec | undefined {
  return policy.get(id);
}
// The look a name states for a profile: the first a resolver gives.
export async function resolveLook(name: string, profile: WorkcellProfile): Promise<Look | undefined> {
  for (const resolver of resolvers) {
    const look = await resolver(name, profile);
    if (look) return look;
  }
}
// The name a policy renderer's client reports, checked where it enters a session trace.
export function rendererName(client: PolicyRendererClient): PolicyRendererName {
  if (!isPolicyRendererName(client.renderer) || !client.renderer.includes(':'))
    throw new Error('A policy renderer names itself by its id and its build, as id:build');
  return client.renderer;
}

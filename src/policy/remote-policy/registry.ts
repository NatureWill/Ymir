import type { Workcell } from '../../sim/contract';
import type { RemotePolicyTrace } from '../../sim/recording';
import {
  jointPchipPolicy,
  jointPchipProfiles,
  remotePolicyProfileEntries,
  remotePolicyProfileEntry,
  setRemotePolicyProfileEntry,
  type RemotePolicyProfileEntry,
} from '../../sim/brand';
import { pchip } from './pchip';
import type { Geometry, RemotePolicyController } from './types';

// The brand in effect and the names it gives the remote policy live in the contract's leaf. They are stated again
// here, where every host and embedding program reads them.
export {
  brandLabel,
  configureRemotePolicyBrand,
  isJointPchip,
  isRemotePolicyId,
  jointPchipProfiles,
  remotePolicyBrand,
  remotePolicyOrchestratePaths,
  remotePolicyRoutePrefixes,
  tracePath,
  type RemotePolicyBrand,
} from '../../sim/brand';

// What a live controller starts from: the training geometry and the command the robot holds at tick 0.
export type RemotePolicyControllerOptions = { geometry?: Geometry; held?: number[] } & Record<string, unknown>;
// A controller profile a station can name. It executes the replies of a session on the simulation clock.
export interface RemotePolicyProfileSpec extends RemotePolicyProfileEntry {
  // The controller of a live run.
  createController(spec: Workcell, options?: RemotePolicyControllerOptions): RemotePolicyController;
  // Checks the profile fields of a recorded trace and returns the controller that replays it. A profile without
  // this records traces that no host can check.
  validateTrace?(trace: RemotePolicyTrace, spec: Workcell, horizon: number): RemotePolicyController;
}
// Whether a profile the contract knows has its controller: every profile has one once this module has loaded.
const hasController = (entry: RemotePolicyProfileEntry | undefined): entry is RemotePolicyProfileSpec =>
  entry !== undefined && 'createController' in entry;
// Adds a controller profile under the id a station's `controller` names, or replaces the one registered under it.
export function registerRemotePolicyProfile(profileId: string, spec: RemotePolicyProfileSpec): void {
  setRemotePolicyProfileEntry(profileId, spec);
}
export function remotePolicyProfile(profileId: string): RemotePolicyProfileSpec | undefined {
  const entry = remotePolicyProfileEntry(profileId);
  return hasController(entry) ? entry : undefined;
}
export function remotePolicyProfiles(): Record<string, RemotePolicyProfileSpec> {
  return Object.fromEntries(
    Object.entries(remotePolicyProfileEntries()).filter(
      (entry): entry is [string, RemotePolicyProfileSpec] => hasController(entry[1])
    )
  );
}

// The controllers of the joint PCHIP profiles every host carries, beside the policy the contract's leaf names for
// each.
for (const profile of jointPchipProfiles)
  registerRemotePolicyProfile(profile, {
    get policy() {
      return jointPchipPolicy(profile);
    },
    createController: (spec, options) => pchip.start(spec, options?.geometry, options?.held ?? []),
    validateTrace: (trace, spec, horizon) => pchip.read(trace, spec, horizon),
  });

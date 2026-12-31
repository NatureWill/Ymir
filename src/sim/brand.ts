// The leaf of the simulation contract: how the remote policy is named, and the policy each controller profile runs
// under. It imports nothing, so the contract and everything above it read the brand and the profiles without
// reaching the modules that execute the policy.

// How the remote policy is named wherever a person, a command line, a URL or a file meets it. The source names it
// `remote-policy` throughout, and everything a user sees or a recording keeps comes from the brand in effect. The
// default brand is the public Natura-1, so its command lines, routes and recordings stay as they are.
export interface RemotePolicyBrand {
  // The policy id a run chooses with `--policy` and a recording names.
  id: string;
  // Every id that names the policy: on a command line, in the prefix of its options and in a recorded policy.
  aliases: readonly string[];
  // The name a person reads.
  label: string;
  // The key a recording keeps the session trace under.
  traceKey: string;
  // Every key a recording may hold its session trace under.
  acceptedTraceKeys: readonly string[];
  // The path prefix of the workbench server's gateway routes.
  routePrefix: string;
  // The path of the orchestrator WebSocket of the workbench server.
  wsOrchestratePath: string;
  // The file under the user's ymir configuration directory that keeps the gateway origin and key path.
  configFile: string;
  // Environment variables that state the gateway origin and key path in place of the configuration file.
  envOriginVar: string;
  envKeyFileVar: string;
}
// The neutral names, which every brand accepts beside its own.
const neutralId = 'remote-policy',
  neutralTraceKey = 'remotePolicy',
  neutralOrchestratePath = '/agent/remote-policy-orchestrate';
const defaultBrand: RemotePolicyBrand = {
  id: 'natura-1',
  aliases: ['natura-1', neutralId],
  label: 'Natura-1',
  traceKey: 'natura1',
  acceptedTraceKeys: ['natura1', neutralTraceKey],
  routePrefix: '/natura-1',
  wsOrchestratePath: neutralOrchestratePath,
  configFile: 'natura-1.json',
  envOriginVar: 'YMIR_REMOTE_POLICY_ORIGIN',
  envKeyFileVar: 'YMIR_REMOTE_POLICY_KEY_FILE',
};
const unique = (values: readonly string[]) => [...new Set(values)];
let brand = defaultBrand;
// Replaces the stated fields of the brand. A program that embeds the simulator calls this before it runs anything,
// on the host and in the workbench alike. The brand's own id and trace key and the neutral ones are always accepted.
export function configureRemotePolicyBrand(partial: Partial<RemotePolicyBrand>): void {
  const next = { ...brand, ...partial };
  if (
    !/^[a-z][a-z0-9-]{0,31}$/.test(next.id) ||
    !next.label ||
    !/^[A-Za-z][A-Za-z0-9]{0,31}$/.test(next.traceKey) ||
    ![next.routePrefix, next.wsOrchestratePath].every((path) => /^\/[\w./-]+$/.test(path)) ||
    !/^[\w.-]+\.json$/.test(next.configFile)
  )
    throw new Error('Invalid remote policy brand');
  brand = {
    ...next,
    aliases: unique([next.id, ...next.aliases, neutralId]),
    acceptedTraceKeys: unique([next.traceKey, ...next.acceptedTraceKeys, neutralTraceKey]),
  };
}
export function remotePolicyBrand(): RemotePolicyBrand {
  return brand;
}
// The brand's name as a message states it, and the path of a part of a recording's session trace as an error names
// it.
export const brandLabel = () => brand.label;
export const tracePath = (part?: string) => `/${brand.id}` + (part ? `/${part}` : '');
// Whether an id names the remote policy under the brand in effect.
export function isRemotePolicyId(id: unknown): id is string {
  return typeof id === 'string' && brand.aliases.includes(id);
}
// The route prefixes the workbench server answers the gateway routes under: the brand's, then one per alias.
export function remotePolicyRoutePrefixes(): string[] {
  return unique([brand.routePrefix, ...brand.aliases.map((alias) => '/' + alias)]);
}
// The paths the workbench server accepts the orchestrator WebSocket at: the brand's, the neutral one, then one per
// alias.
export function remotePolicyOrchestratePaths(): string[] {
  return unique([
    brand.wsOrchestratePath,
    neutralOrchestratePath,
    ...brand.aliases.map((alias) => `/agent/${alias}-orchestrate`),
  ]);
}

// The remote policy under one controller profile: the id of the brand in effect, and the profile a station names.
export interface RemotePolicy {
  id: string;
  version: number;
  profile: string;
}
// What the contract reads of a controller profile a station can name: the policy a run under it reports and its
// recording names. The remote policy's registry keeps the controller of each profile beside it.
export interface RemotePolicyProfileEntry {
  readonly policy: RemotePolicy;
}
const profiles: Record<string, RemotePolicyProfileEntry> = {};
// Adds a controller profile under the id a station's `controller` names, or replaces the one registered under it.
export function setRemotePolicyProfileEntry(profileId: string, entry: RemotePolicyProfileEntry): void {
  if (!/^[a-z][a-z0-9-]*@[1-9][0-9]*$/.test(profileId)) throw new Error(`Invalid controller profile id ${profileId}`);
  profiles[profileId] = entry;
}
export function remotePolicyProfileEntry(profileId: string): RemotePolicyProfileEntry | undefined {
  return Object.hasOwn(profiles, profileId) ? profiles[profileId] : undefined;
}
export function remotePolicyProfileEntries(): Record<string, RemotePolicyProfileEntry> {
  return { ...profiles };
}

// The joint PCHIP profiles every host carries. Their traces state no profile of their own, and their policy takes
// the id of the brand in effect. They are named here, so a contract that loads alone accepts the stations that name
// them, and the remote policy's registry adds their controllers.
export const jointPchipProfiles = ['rokae-wuji-joint-pchip@1', 'rokae-wuji-joint-pchip@2'] as const;
export function isJointPchip(profileId: unknown): boolean {
  return (jointPchipProfiles as readonly unknown[]).includes(profileId);
}
// The policy of a joint PCHIP profile, under the id of the brand in effect when it is read.
export const jointPchipPolicy = (profile: string): RemotePolicy => ({ id: brand.id, version: 1, profile });
for (const profile of jointPchipProfiles)
  setRemotePolicyProfileEntry(profile, {
    get policy() {
      return jointPchipPolicy(profile);
    },
  });

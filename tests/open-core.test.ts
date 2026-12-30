import { afterAll, describe, expect, test } from 'bun:test';
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { runBatch } from '../src/host/batch';
import { cliCommand, registerCliCommand, registerServerRoutes } from '../src/host/cli-registry';
import { installation, localManifest, localPhysics, root } from '../src/host/local';
import {
  getOfflineRenderer,
  offlineRenderers,
  policyRenderers,
  registerLookResolver,
  registerOfflineRenderer,
  registerPolicyRenderer,
  resolveLook,
  type PolicyRendererClient,
} from '../src/host/render-registry';
import { hostStage } from '../src/host/remote-policy';
import { serve } from '../src/host/serve';
import { openDynamics } from '../src/host/sidecar';
import { resolveWorkcellProfile } from '../src/host/workcell-profile';
import { hostBackends, physicsBackend, physicsBackends, registerPhysicsBackend } from '../src/physics/backend';
import { readTrace } from '../src/policy/remote-policy/recording';
import {
  configureRemotePolicyBrand,
  isRemotePolicyId,
  jointPchipProfiles,
  registerRemotePolicyProfile,
  remotePolicyBrand,
  remotePolicyOrchestratePaths,
  remotePolicyProfile,
  remotePolicyProfiles,
  remotePolicyRoutePrefixes,
  tracePath,
} from '../src/policy/remote-policy/registry';
import { checkJpeg } from '../src/policy/remote-policy/wire';
import { rigidLayout, renderSceneFormat } from '../src/render/layout';
import { nominalTCanvas, nominalWristCameras, tcanvasOf, wristCamerasOf } from '../src/render/cameras';
import { bytes64, policies, readInstallation, readPolicy, readWorkcell, stationPolicy } from '../src/sim/contract';
import {
  isRecordingFormat,
  readRecording,
  recordingFormat,
  registerRecordingFormat,
  traceField,
  traceOf,
  type RemotePolicyTrace,
} from '../src/sim/recording';
import { openEpisode } from '../src/task/open';
import { resolveTask } from '../src/task/task';
import { applyInstallation, configureWorkbench, workbenchFeatures } from '../src/web/features';
import dropInput from '../examples/drop.json';
import pushInput from '../examples/push.json';
import pushBlock from '../assets/scenes/push-block.json';
// The example tasks register their teachers.
import '../examples';

const directory = mkdtempSync(join(tmpdir(), 'ymir-open-core-test-'));
afterAll(() => rmSync(directory, { recursive: true, force: true }));
const cli = join(root, 'src/host/cli.ts');
const spec = await localManifest();
const natura1 = { ...remotePolicyBrand() };
// Runs the command line in a process of its own, with what the environment adds.
function sim(args: string[], env: Record<string, string> = {}, entry = cli) {
  const run = Bun.spawnSync([process.execPath, entry, ...args], { env: { ...process.env, ...env } });
  const text = (run.exitCode === 0 ? run.stdout : run.stderr).toString().trim().split('\n').at(-1) ?? '';
  return { code: run.exitCode, result: text ? JSON.parse(text) : undefined };
}
// A recording of a short episode in which the robot holds still.
function heldRecording() {
  const episode = openEpisode(world, resolveTask(dropInput, spec), 42, { capture: true, horizonTicks: 24 });
  episode.advance(24);
  return episode.recording();
}
const world = await localPhysics(spec);
afterAll(() => world.close());

describe('remote policy brand', () => {
  test('the default brand is the public Natura-1, with the neutral names beside it', () => {
    expect(natura1).toMatchObject({
      id: 'natura-1',
      aliases: ['natura-1', 'remote-policy'],
      label: 'Natura-1',
      traceKey: 'natura1',
      acceptedTraceKeys: ['natura1', 'remotePolicy'],
      routePrefix: '/natura-1',
      wsOrchestratePath: '/agent/remote-policy-orchestrate',
      configFile: 'natura-1.json',
    });
    expect(remotePolicyRoutePrefixes()).toEqual(['/natura-1', '/remote-policy']);
    expect(remotePolicyOrchestratePaths()).toEqual(['/agent/remote-policy-orchestrate', '/agent/natura-1-orchestrate']);
    expect(['natura-1', 'remote-policy', 'teacher', undefined].map(isRemotePolicyId)).toEqual([true, true, false, false]);
    expect(stationPolicy(spec)).toEqual({ id: 'natura-1', version: 1, profile: 'rokae-wuji-joint-pchip@1' });
    expect(tracePath('profile')).toBe('/natura-1/profile');
  });
  test('another brand renames the policy and still reads what Natura-1 wrote', () => {
    try {
      configureRemotePolicyBrand({
        id: 'acme-1',
        label: 'Acme-1',
        aliases: ['acme-1', 'natura-1'],
        traceKey: 'acme1',
        acceptedTraceKeys: ['acme1', 'natura1'],
        routePrefix: '/acme-1',
        wsOrchestratePath: '/agent/acme-1-orchestrate',
      });
      expect(remotePolicyBrand().aliases).toEqual(['acme-1', 'natura-1', 'remote-policy']);
      expect(remotePolicyBrand().acceptedTraceKeys).toEqual(['acme1', 'natura1', 'remotePolicy']);
      expect(remotePolicyRoutePrefixes()).toEqual(['/acme-1', '/natura-1', '/remote-policy']);
      expect(remotePolicyOrchestratePaths()).toEqual([
        '/agent/acme-1-orchestrate',
        '/agent/remote-policy-orchestrate',
        '/agent/natura-1-orchestrate',
      ]);
      // The built-in profiles report the brand's id, and a station without a controller is named by its label.
      expect(stationPolicy(spec)).toEqual({ id: 'acme-1', version: 1, profile: 'rokae-wuji-joint-pchip@1' });
      expect(() => stationPolicy({ station: { id: 'bare', mountHeightM: 0.4 } })).toThrow('no Acme-1 controller');
      // A recording keeps its trace under the brand's key, and one under an accepted key is still found.
      const trace = { sessionId: '7' } as RemotePolicyTrace;
      expect(traceField(trace)).toEqual({ acme1: trace } as object);
      for (const key of ['acme1', 'natura1', 'remotePolicy']) expect(traceOf({ [key]: trace })).toBe(trace);
      expect(traceOf({ other: trace })).toBeUndefined();
      // A recorded policy keeps the id it was written under.
      for (const id of ['acme-1', 'natura-1', 'remote-policy'])
        expect(readPolicy({ id, version: 1, profile: 'rokae-wuji-joint-pchip@1' })).toEqual({ id, version: 1, profile: 'rokae-wuji-joint-pchip@1' });
      expect(() => readPolicy({ id: 'other-1', version: 1, profile: 'rokae-wuji-joint-pchip@1' })).toThrow('/policy');
      // A recording that holds two traces is refused.
      const twice = { ...heldRecording(), acme1: trace, natura1: trace };
      expect(() => readRecording(twice, spec, readTrace)).toThrow('/acme-1: Expected one session trace');
    } finally {
      configureRemotePolicyBrand(natura1);
    }
    expect(remotePolicyBrand()).toEqual(natura1);
    expect(() => configureRemotePolicyBrand({ id: 'Not An Id' })).toThrow('Invalid remote policy brand');
  });
});

describe('controller profiles', () => {
  test('core registers both joint PCHIP profiles, and a station may name any registered profile', () => {
    expect(Object.keys(remotePolicyProfiles())).toEqual([...jointPchipProfiles]);
    for (const id of jointPchipProfiles) expect(remotePolicyProfile(id)!.policy).toEqual({ id: 'natura-1', version: 1, profile: id });
    const base = installation(),
      named = (controller: string) => ({
        ...base,
        defaultStation: 'bench',
        stations: { bench: { mountHeightM: 0.4, controller, machineId: 'cell-7' } },
      });
    expect(() => readInstallation(named('acme-arm@1'))).toThrow('/installation');
    const controller = remotePolicyProfile(jointPchipProfiles[0])!;
    registerRemotePolicyProfile('acme-arm@1', {
      policy: { id: 'natura-1', version: 3, profile: 'acme-arm@1' },
      createController: controller.createController,
    });
    const read = readInstallation(named('acme-arm@1'));
    expect(read.stations.bench).toEqual({ mountHeightM: 0.4, controller: 'acme-arm@1', machineId: 'cell-7' });
    expect(stationPolicy({ station: { id: 'bench', ...read.stations.bench } })).toEqual({
      id: 'natura-1',
      version: 3,
      profile: 'acme-arm@1',
    });
    // A recorded policy names a registered profile at its version.
    expect(readPolicy({ id: 'natura-1', version: 3, profile: 'acme-arm@1' }).id).toBe('natura-1');
    for (const policy of [
      { id: 'natura-1', version: 1, profile: 'acme-arm@1' },
      { id: 'natura-1', version: 1, profile: 'unknown-arm@1' },
      { id: 'natura-1', version: 3, profile: 'acme-arm@1', extra: true },
    ])
      expect(() => readPolicy(policy)).toThrow('/policy');
    expect(() => registerRemotePolicyProfile('Bad Id', controller)).toThrow('Invalid controller profile id');
  });
  test('a recording names teleoperation at either of its versions', () => {
    expect(readPolicy({ id: 'teleop', version: 1 })).toEqual(policies.teleop);
    expect(readPolicy({ id: 'teleop', version: 2 })).toEqual({ id: 'teleop', version: 2 });
    expect(() => readPolicy({ id: 'teleop', version: 3 })).toThrow('/policy');
  });
});

describe('recordings', () => {
  test('a host reads every registered format and writes the default one', () => {
    const recording = heldRecording();
    expect([recordingFormat(), recording.format]).toEqual(['ymir-episode@1', 'ymir-episode@1']);
    expect(() => readRecording({ ...recording, format: 'ymir-episode@9' }, spec, readTrace)).toThrow('/recording');
    try {
      registerRecordingFormat('ymir-episode@9');
      expect([isRecordingFormat('ymir-episode@9'), recordingFormat()]).toEqual([true, 'ymir-episode@1']);
      expect(readRecording({ ...recording, format: 'ymir-episode@9' }, spec, readTrace).format).toBe('ymir-episode@9');
      registerRecordingFormat('ymir-episode@9', true);
      expect(heldRecording().format).toBe('ymir-episode@9');
    } finally {
      registerRecordingFormat('ymir-episode@1', true);
    }
    expect(heldRecording().format).toBe('ymir-episode@1');
    expect(() => registerRecordingFormat('episode')).toThrow('Invalid recording format');
  });
  test('a recording made before its package stated its cameras still replays on that package', () => {
    const recording = heldRecording();
    expect(Object.keys(spec)).toEqual(expect.arrayContaining(['wristCameras', 'tcanvas']));
    const { wristCameras: _, tcanvas: __, ...before } = spec;
    expect(readRecording({ ...recording, workcell: before }, spec, readTrace).workcell).toEqual(before as typeof spec);
    // What an engine reads must still agree, and so must a camera the recording does state.
    for (const workcell of [
      { ...before, modelSha256: '0'.repeat(64) },
      { ...spec, tcanvas: { ...spec.tcanvas!, width: 640 } },
    ])
      expect(() => readRecording({ ...recording, workcell }, spec, readTrace)).toThrow('/recording');
  });
  test('a manifest states its calibrated cameras, and a view falls back to the nominal calibration', () => {
    expect(wristCamerasOf(spec)).toEqual(nominalWristCameras);
    expect(tcanvasOf(spec)).toEqual(nominalTCanvas);
    const { wristCameras: _, tcanvas: __, ...before } = spec;
    expect(wristCamerasOf(before as typeof spec)).toBe(nominalWristCameras);
    expect(tcanvasOf(before as typeof spec)).toBe(nominalTCanvas);
    const base = installation();
    expect(readWorkcell(before, base)).toEqual(before as typeof spec);
    for (const change of [
      { tcanvas: { ...nominalTCanvas, height: 300 } },
      { wristCameras: { ...nominalWristCameras, left: { ...nominalWristCameras.left, bodyFromCamera: [1, 0, 0] } } },
      { sourceRevision: '' },
      { armTracker: { ...spec.armTracker, admission: { ...spec.armTracker.admission, softUpperRad: [9, 0, 0, 0, 0, 0, 0] } } },
    ])
      expect(() => readWorkcell({ ...spec, ...change }, base)).toThrow('/workcell');
    // Soft limits lie inside the admitted travel, and a joint may have none.
    const { lowerRad, upperRad } = spec.armTracker.admission;
    const soft = { softLowerRad: lowerRad.map((v, i) => (i ? null : v + 0.1)), softUpperRad: upperRad.map((v) => v - 0.1) };
    const stated = { ...spec, sourceRevision: 'r1', armTracker: { ...spec.armTracker, admission: { ...spec.armTracker.admission, ...soft } } };
    expect(readWorkcell(stated, base).armTracker.admission).toMatchObject(soft);
  });
});

describe('physics backends', () => {
  test('a run names the default engine or a registered one, which its command starts', async () => {
    expect([hostBackends(), physicsBackends()]).toEqual([['mujoco-native'], ['mujoco-wasm', 'mujoco-native']]);
    expect(physicsBackend('mujoco-native')).toMatchObject({ id: 'mujoco-native', deviceKind: 'cpu' });
    expect(await openDynamics(undefined, spec)).toBeUndefined();
    expect(await openDynamics('mujoco-wasm', spec)).toBeUndefined();
    await expect(openDynamics('twin-engine', spec)).rejects.toThrow('Choose mujoco-wasm or one of mujoco-native');
    // An engine registered under another name starts by its own command, and must report that name.
    registerPhysicsBackend({ id: 'twin-engine', command: physicsBackend('mujoco-native')!.command, repeatable: true });
    expect(hostBackends()).toEqual(['mujoco-native', 'twin-engine']);
    await expect(openDynamics('twin-engine', spec)).rejects.toThrow('Expected the twin-engine engine, started mujoco-native');
    for (const id of ['mujoco-wasm', 'Bad Id'])
      expect(() => registerPhysicsBackend({ id, command: () => [] })).toThrow('Invalid physics backend id');
  }, 120_000);
  // Stands in for the command line an episode's process runs: it holds its device for a while and fails if another
  // episode holds it.
  const standIn = `
import { mkdirSync, rmdirSync } from 'node:fs';
import { join } from 'node:path';
const args = process.argv, device = process.env.YMIR_PHYSICS_DEVICE ?? 'none';
const held = join(import.meta.dir, 'device-' + device);
if (device !== 'none')
  try { mkdirSync(held); } catch { console.error(JSON.stringify({ error: 'Two episodes on device ' + device })); process.exit(1); }
await Bun.sleep(60);
if (device !== 'none') rmdirSync(held);
const id = args[args.indexOf('--physics') + 1];
console.log(JSON.stringify({ horizonTicks: 1, physics: { id }, episodes: [{ success: true, device }] }));
`;
  test('a batch shares its devices among the episodes of an engine that integrates on a GPU', async () => {
    registerPhysicsBackend({ id: 'gpu-engine', command: () => [], deviceKind: 'gpu', repeatable: false });
    const here = join(directory, 'devices');
    mkdirSync(here);
    const file = join(here, 'task.json'),
      entry = join(here, 'entry.js');
    const scene = { extends: 'workstation', objects: pushBlock.objects };
    await Bun.write(file, JSON.stringify({ ...pushInput, scene, episodes: { seeds: [1, 2, 3, 4, 5, 6] } }));
    await Bun.write(entry, standIn);
    const summary = await runBatch([file], spec, {
      out: join(here, 'out'),
      run: [],
      entry,
      physics: ['gpu-engine'],
      devices: ['0', '1'],
    });
    expect(summary).toMatchObject({ devices: ['0', '1'], episodes: 6, judged: 6, errors: 0 });
    const used = summary.tasks[0].results.map((episode) => episode.device);
    expect(new Set(used)).toEqual(new Set(['0', '1']));
    // An engine on the processor takes no device, and devices need an engine that takes them.
    const beside = await runBatch([file], spec, {
      out: join(here, 'beside'),
      run: [],
      entry,
      physics: ['mujoco-native', 'gpu-engine'],
      devices: ['0'],
      jobs: 2,
    });
    expect(beside).toMatchObject({ episodes: 12, judged: 12, errors: 0 });
    for (const episode of beside.tasks[0].results)
      expect(episode.device).toBe(episode.physics === 'gpu-engine' ? '0' : 'none');
    for (const options of [{ physics: ['mujoco-native'], devices: ['0'] }, { physics: ['gpu-engine'], devices: ['0', '0'] }, { physics: ['gpu-engine'], devices: [] }])
      await expect(runBatch([file], spec, { out: join(here, 'refused'), run: [], entry, ...options })).rejects.toThrow('/devices');
  }, 120_000);
});

describe('renderers', () => {
  test('a frame lays out the rigid shapes and then the bones of each skin', () => {
    expect(renderSceneFormat).toBe('ymir-render-scene@3');
    const shape = (id: number) => ({ id, name: `shape_${id}`, kind: 7, mesh: 0, size: [0, 0, 0], color: [1, 1, 1] });
    const skin = (name: string, bones: number[]) => ({ name, bones }) as never;
    expect(rigidLayout({ shapes: [shape(4), shape(9)], skins: [skin('l_glove', [20, 21, 22]), skin('r_glove', [30, 31])] })).toEqual({
      geoms: [4, 9, 20, 21, 22, 30, 31],
      rigid: 2,
      skins: [
        { name: 'l_glove', row: 2, bones: 3 },
        { name: 'r_glove', row: 5, bones: 2 },
      ],
    });
    expect(rigidLayout({ shapes: [] })).toEqual({ geoms: [], rigid: 0, skins: [] });
  });
  test('the simulator carries no renderer of its own, and a registered one is found by its name', async () => {
    expect([offlineRenderers(), policyRenderers()]).toEqual([[], []]);
    registerOfflineRenderer('still', { render: async (path, opts) => ({ path, opts }), inspect: async () => ({ build: '1' }) });
    expect(offlineRenderers()).toEqual(['still']);
    expect(await getOfflineRenderer('still')!.render('a.json', { width: 8 })).toEqual({ path: 'a.json', opts: { width: 8 } });
    expect(getOfflineRenderer('other')).toBeUndefined();
    expect(() => registerOfflineRenderer('Bad Id', { render: async () => 0 })).toThrow('Invalid renderer id');
    // The resolver registered last is asked first, and a name none knows has no look.
    const profile = resolveWorkcellProfile();
    registerLookResolver((name) => (name === 'oak' ? { id: 'oak', surfaces: { table_top: { repeat: [2, 2] } } } : undefined));
    registerLookResolver((name) => (name === 'oak' ? { id: 'oak', surfaces: {}, renderer: { still: { exposure: 1 } } } : undefined));
    expect(await resolveLook('oak', profile)).toEqual({ id: 'oak', surfaces: {}, renderer: { still: { exposure: 1 } } });
    expect(await resolveLook('ash', profile)).toBeUndefined();
  });
  test('a policy renderer draws what a session sees of an episode on the host', async () => {
    let closed = 0;
    const exposed: (object | undefined)[] = [];
    const client: PolicyRendererClient = {
      renderer: 'still:1.0',
      expose: async (_world, options) => {
        exposed.push(options);
        const [width, height] = options?.tcanvas ? [448, 384] : [448, 256];
        return { camera: 'head_rgb', width, height, pixels: new Uint8Array(width * height * 3).fill(96) };
      },
      close: async () => void closed++,
    };
    registerPolicyRenderer('still', { create: async () => client });
    expect(policyRenderers()).toEqual(['still']);
    const task = resolveTask(pushInput, spec),
      stage = hostStage(world, task, 42, client, { policy: stationPolicy(spec), horizonTicks: 120 });
    expect([stage.renderer, stage.initial.tick, stage.initial.joints.length]).toEqual(['still:1.0', 0, 54]);
    // The session appends targets and advances the episode's own clock, and exposes at the tick it stands at.
    const targets = Object.fromEntries(spec.joints.map((joint) => [joint.name, joint.home]));
    await stage.host.append([{ tick: 0, targets }], 40);
    expect(await stage.host.advance(40)).toMatchObject({ tick: 40, done: false });
    const frame = await stage.host.expose();
    expect([frame.tick, frame.camera.length]).toEqual([40, 16]);
    checkJpeg(bytes64(frame.jpeg), 256);
    checkJpeg(bytes64((await stage.host.expose({ tcanvas: true })).jpeg), 384);
    expect(exposed).toEqual([undefined, { tcanvas: true }]);
    expect(await stage.state()).toMatchObject({ tick: 40, done: false });
    await stage.host.append([], 120);
    expect(await stage.host.advance(80)).toMatchObject({ tick: 120, done: true });
    expect((await stage.result()).tick).toBe(120);
    // A renderer names itself by its id and build.
    const unnamed = { ...client, renderer: 'still' as never };
    expect(() => hostStage(world, task, 42, unnamed, { policy: stationPolicy(spec), horizonTicks: 120 })).toThrow('id:build');
    expect(closed).toBe(0);
  });
});

describe('command line and server extensions', () => {
  // What a program that embeds the simulator registers before the command line runs.
  const extension = join(directory, 'extension.ts'),
    wrapper = join(directory, 'wrapper.ts');
  const registers = `
import { registerCliCommand, registerReplayHandler } from ${JSON.stringify(join(root, 'src/host/cli-registry.ts'))};
import { registerOfflineRenderer } from ${JSON.stringify(join(root, 'src/host/render-registry.ts'))};
import { registerPhysicsBackend } from ${JSON.stringify(join(root, 'src/physics/backend.ts'))};
registerCliCommand('greet', { help: 'greet NAME ... greets', run: async (args, ctx) => ({ greeted: args, core: ctx.coreRoot }) });
registerCliCommand('quiet', { help: 'quiet prints nothing', run: async () => undefined });
registerReplayHandler((input) => input.endsWith('.zip'), async (args) => ({ archive: args }));
registerOfflineRenderer('still', { render: async (path, opts) => ({ drew: path, ...opts }), inspect: async () => ({ build: '1.0' }) });
registerPhysicsBackend({ id: 'gpu-engine', command: () => ['true'], deviceKind: 'gpu' });
`;
  test('YMIR_HOST_EXTENSIONS loads what a program registers before the command line runs', async () => {
    await Bun.write(extension, registers);
    const env = { YMIR_HOST_EXTENSIONS: extension };
    expect(sim(['greet', 'a', '--b'], env)).toEqual({ code: 0, result: { greeted: ['a', '--b'], core: root } });
    expect(sim(['quiet'], env)).toEqual({ code: 0, result: undefined });
    // A registered replay handler takes the inputs its predicate names, and the simulator's replay the others.
    expect(sim(['replay', 'take.zip', '--verbose'], env).result).toEqual({ archive: ['take.zip', '--verbose'] });
    const help = sim(['help'], env).result;
    expect(help.commands.greet).toBe('greet NAME ... greets');
    expect(help.commands.render).toContain('--renderer still');
    expect([help.offlineRenderers, help.physics]).toEqual([['still'], ['mujoco-wasm', 'mujoco-native', 'gpu-engine']]);
    // A registered offline renderer draws a recording, with the options the command line states.
    const recording = join(directory, 'held.json');
    await Bun.write(recording, JSON.stringify(heldRecording()));
    expect(sim(['render', recording, '--renderer', 'still', '--width', '640', '--look', 'oak'], env).result).toEqual({
      drew: recording,
      width: 640,
      look: 'oak',
    });
    expect(sim(['render', recording, '--renderer', 'other'], env)).toMatchObject({ code: 1, result: { field: '/arguments' } });
    // Without the extension the simulator has neither the commands nor a renderer.
    for (const args of [['greet', 'a'], ['render', recording, '--renderer', 'still']])
      expect(sim(args)).toMatchObject({ code: 1, result: { field: '/arguments' } });
    const plain = sim(['help']).result;
    expect([plain.commands.render, plain.offlineRenderers, plain.workcell]).toEqual([undefined, undefined, 'rokae-wuji-20261124']);
    // The public names of the default brand stay as they are.
    expect(plain.policies.natura1).toEqual({ id: 'natura-1', version: 1, profile: 'rokae-wuji-joint-pchip@1' });
    expect(plain.natura1ProfilesByStation).toEqual({ nominal: plain.policies.natura1 });
  }, 120_000);
  test('a program imports what it registers and then runs the command line', async () => {
    await Bun.write(extension, registers);
    await Bun.write(
      wrapper,
      `import ${JSON.stringify(extension)};\nimport { runCli } from ${JSON.stringify(cli)};\nawait runCli(process.argv.slice(2));\n`
    );
    expect(sim(['greet', 'b'], {}, wrapper).result).toEqual({ greeted: ['b'], core: root });
    expect(sim(['validate', join(root, 'examples/drop.json')], {}, wrapper).result.valid).toBe(true);
    // Importing the command line runs nothing by itself.
    const silent = join(directory, 'silent.ts');
    await Bun.write(silent, `import ${JSON.stringify(cli)};\n`);
    expect(sim(['help'], {}, silent)).toEqual({ code: 0, result: undefined });
  }, 120_000);
  test('a registered command replaces one of the simulator and registered routes answer before the server', async () => {
    registerCliCommand('inspect', { help: 'inspect, replaced', run: async () => ({ replaced: true }) });
    expect(await cliCommand('inspect')!.run([], { entry: cli, coreRoot: root })).toEqual({ replaced: true });
    expect(() => registerCliCommand('help', { help: '', run: async () => 0 })).toThrow('Invalid command name');
    registerServerRoutes(async (_request, url) => (url.pathname === '/ext/ping' ? Response.json({ pong: true }) : undefined));
    const server = serve(0, directory, undefined, undefined, undefined, { mcp: 'none' });
    try {
      expect(await (await fetch(new URL('/ext/ping', server.url))).json()).toEqual({ pong: true });
      // The gateway routes answer under the brand's prefix and under the neutral one.
      for (const prefix of ['/natura-1', '/remote-policy'])
        expect(await (await fetch(new URL(prefix + '/config', server.url))).json()).toEqual({ origin: null });
      expect((await fetch(new URL('/other/config', server.url))).status).toBe(404);
    } finally {
      server.stop(true);
    }
  });
});

describe('workcell profiles', () => {
  const profiles = join(directory, 'profiles'),
    variant = join(profiles, 'bench-variant');
  const base = resolveWorkcellProfile();
  test('the default profile states the installation the hosts run', () => {
    expect(base.name).toBe('rokae-wuji-20261124');
    expect(base.installation).toEqual({
      id: 'rokae-wuji@1',
      archiveSha256: '300a88339ade052a0897353fbc9fa02a54f176f7f04b0f91ea707b9e2fee3d23',
      scene: 'workstation',
      library: 'objects',
      stations: { nominal: { mountHeightM: 0.4, controller: 'rokae-wuji-joint-pchip@1' } },
      defaultStation: 'nominal',
      defaultGloveGrip: 'high',
      tableLook: 'wood095',
      housing: { mode: 'always', asset: 'n001' },
      trainingGeometrySha256: 'b79a578beccccae0a23616c5a479b236d5856d700e904efc08f73900d4244d7e',
    });
    expect(installation()).toEqual(base.installation);
  });
  test('a profile is found by its name in the listed directories, by its path and by --workcell', async () => {
    mkdirSync(variant, { recursive: true });
    const stated = {
      name: 'bench-variant',
      id: 'rokae-wuji@1',
      archiveSha256: base.installation.archiveSha256,
      scene: 'workstation',
      library: 'objects',
      defaultStation: 'bench',
      housing: { mode: 'off' },
      stations: { bench: { mountHeightM: 0.35, controller: 'rokae-wuji-joint-pchip@2', machineId: 'cell-7' } },
    };
    await Bun.write(join(variant, 'profile.json'), JSON.stringify(stated));
    expect(() => resolveWorkcellProfile('bench-variant')).toThrow('Unknown workcell profile bench-variant');
    const before = process.env.YMIR_WORKCELL_PROFILES_DIR;
    try {
      process.env.YMIR_WORKCELL_PROFILES_DIR = profiles;
      const found = resolveWorkcellProfile('bench-variant');
      expect([found.name, found.directory]).toEqual(['bench-variant', variant]);
      expect(found.installation).toMatchObject({ defaultStation: 'bench', housing: { mode: 'off' }, stations: stated.stations });
      expect(found.installation.tableLook).toBeUndefined();
      // The repository's own profiles stay beside the listed ones.
      expect(resolveWorkcellProfile('rokae-wuji-20261124').name).toBe('rokae-wuji-20261124');
    } finally {
      if (before === undefined) delete process.env.YMIR_WORKCELL_PROFILES_DIR;
      else process.env.YMIR_WORKCELL_PROFILES_DIR = before;
    }
    for (const path of [variant, join(variant, 'profile.json')]) expect(resolveWorkcellProfile(path).name).toBe('bench-variant');
    // A command line names its profile, by name or by path, and its stations are that profile's.
    const help = sim(['help', '--workcell', 'bench-variant'], { YMIR_WORKCELL_PROFILES_DIR: profiles }).result;
    expect([help.workcell, Object.keys(help.stations)]).toEqual(['bench-variant', ['bench']]);
    expect(help.policies.natura1.profile).toBe('rokae-wuji-joint-pchip@2');
    expect(sim(['help', `--workcell=${variant}`]).result.workcell).toBe('bench-variant');
    expect(sim(['help'], { YMIR_WORKCELL_PROFILE: join(variant, 'profile.json') }).result.workcell).toBe('bench-variant');
    // The prepared packages are of one profile, and a host of another says which to prepare.
    expect(sim(['inspect', '--workcell', variant])).toMatchObject({
      code: 1,
      result: { error: 'Prepare the workcell profile bench-variant with bun run prepare:workcell' },
    });
    expect(sim(['help', '--workcell'])).toMatchObject({ code: 1, result: { field: '/workcell' } });
    expect(sim(['help', '--workcell', 'no-such-profile'])).toMatchObject({ code: 1, result: { field: '/workcell' } });
  }, 120_000);
});

describe('workbench features', () => {
  test('the defaults are the open workbench, a profile dresses it and a program configures it', () => {
    expect(workbenchFeatures()).toEqual({
      teacher: false,
      housingMode: 'always',
      tableLook: 'wood095',
      policyId: 'natura-1',
      policyLabel: 'Natura-1',
      routePrefix: '/natura-1',
      wsOrchestratePath: '/agent/natura-1-orchestrate',
    });
    // The profile's housing and look take the place of the defaults, and a profile without a look has none.
    applyInstallation({ housing: { mode: 'toggle', asset: 'n001' }, tableLook: 'oak' });
    expect(workbenchFeatures()).toMatchObject({ housingMode: 'toggle', tableLook: 'oak', teacher: false });
    applyInstallation({ housing: { mode: 'off' } });
    expect(workbenchFeatures()).toMatchObject({ housingMode: 'off', tableLook: '' });
    // What a program configures stands over both, and the policy's names follow the brand unless configured.
    configureWorkbench({ teacher: true, housingMode: 'always', builtinTaskIds: ['stack-blocks'] });
    expect(workbenchFeatures()).toMatchObject({ teacher: true, housingMode: 'always', tableLook: '', builtinTaskIds: ['stack-blocks'] });
    try {
      configureRemotePolicyBrand({ id: 'acme-1', label: 'Acme-1', routePrefix: '/acme-1' });
      expect(workbenchFeatures()).toMatchObject({
        policyId: 'acme-1',
        policyLabel: 'Acme-1',
        routePrefix: '/acme-1',
        wsOrchestratePath: '/agent/acme-1-orchestrate',
      });
      configureWorkbench({ policyLabel: 'Acme One' });
      expect(workbenchFeatures()).toMatchObject({ policyId: 'acme-1', policyLabel: 'Acme One' });
    } finally {
      configureRemotePolicyBrand(natura1);
    }
  });
});

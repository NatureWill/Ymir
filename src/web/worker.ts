import type loadMuJoCo from '@mujoco/mujoco';
import { readTrace } from '../policy/remote-policy/recording';
import { brandLabel } from '../policy/remote-policy/registry';
import {
  canonical,
  checkCommands,
  checkedHorizon,
  defaultStation,
  humanTeacherPolicy,
  isObject,
  isRemotePolicy,
  manipulationPolicy,
  policies,
  readInstallation,
  readStationManifest,
  readWorkcell,
  recordedManifestPaths,
  partsKey,
  withLibraries,
  sha256,
  stationPolicy,
  type Installation,
  type Workcell,
} from '../sim/contract';
// The example tasks register their teachers.
import '../../examples';
import { Episode } from '../sim/episode';
import { Playback } from '../sim/playback';
import { chooseGloveGrip, type GloveGrip } from '../physics/glove-grip';
import { Physics } from '../physics/mujoco';
import { compareRecording, readRecording, traceOf, type Recording } from '../sim/recording';
import { primaryObject } from '../sim/rules';
import { resolveScene, tableOf } from '../sim/scene';
import { openEpisode, replayEpisode } from '../task/open';
import { readTeleopAction, TeleopController } from '../task/teleop';
import { raycastHeadFromMat4 } from './camera-ray';
import { goalOf, instantiate, loadBuiltin, resolveTask, robotOf, seedsOf, setTarget, type Task } from '../task/task';
import { emptyActivity, recordActivity, recordedActivity } from './activity';
import {
  commandPoses,
  poses,
  readGeometry,
  readObjectPreviews,
  readVisuals,
  releaseCommandState,
  type Visuals,
} from './geometry';
import type { Frame, Geometry, Reply, Request, SceneGeometry, Session, WorkspaceMode } from './protocol';

const host = self as unknown as DedicatedWorkerGlobalScope;
// The installation of the workcell profile the build was made for, which the worker reads as it starts.
let installation: Installation;
// The libraries a program adds after the installation's, which the build that made this bundle read from
// YMIR_LIBRARIES as the host does.
const added = (process.env.YMIR_LIBRARIES ?? '').split(':').filter(Boolean);
interface Workspace {
  mode: WorkspaceMode;
  session: Session;
  // A recording from another engine plays back its samples. Any other recording replays on this engine.
  episode: Episode | Playback;
  source?: Recording;
  comparison?: Frame['comparison'];
  activity: Float32Array<ArrayBuffer>;
}
const workspaces: Partial<Record<WorkspaceMode, Workspace>> = {};
// The task a recording amounts to, for what the workbench shows of a session: its one episode at the recorded start.
function taskOf({ spec, goal, workcell }: Recording): Task {
  return {
    schemaVersion: 1,
    id: spec.task,
    robot: robotOf(workcell),
    scene: { ...spec.scene.ground, objects: spec.scene.objects },
    ...(spec.prompt !== undefined && { prompt: spec.prompt }),
    ...(goal && { success: goal }),
    episodes: { seeds: [spec.seed] },
    horizonTicks: spec.horizonTicks,
  };
}
let liveWorld: Physics, teleopWorld: Physics | undefined, agentWorld: Physics | undefined, replayWorld: Physics | undefined, active: Workspace | undefined;
// Shapes the view draws: the robot, then the environment and objects of the scene. Those a joint moves.
let fixed: number[], drawable: number[], jointed: number[];
let presented: Workcell;
// The model whose environment and objects the view draws.
let presentedModel: Physics['model'] | undefined;
let installed: Record<string, Workcell>;
// The grip the page was opened with, which every run takes. A replay takes its recording's.
let gloveGrip: GloveGrip | undefined;
let timer: ReturnType<typeof setInterval> | undefined;
function send(id: number, reply: Reply, transfer: Transferable[] = []) {
  host.postMessage({ id, reply }, transfer);
}
function pause() {
  clearInterval(timer);
  timer = undefined;
}
function frame(slot: Workspace): Frame {
  const { episode, session, source } = slot;
  if (episode.done && source && episode instanceof Episode && !slot.comparison)
    slot.comparison = compareRecording(source, episode.recording());
  // Contacts of the object the success rule names first, or of the first object.
  const names = session.task.scene.objects.map((o) => o.name);
  const command = episode.commanded(),
    { table = false, robot = [] } = episode.measured.objects[primaryObject(session.goal, names)] ?? {};
  return {
    sample: episode.sample(),
    ...poses(episode.world, drawable),
    command,
    commandPoses: commandPoses(episode.world, jointed, command),
    activity: slot.activity.slice(),
    table,
    robot,
    playing: timer !== undefined,
    done: episode.done,
    result: episode.result(),
    phase: episode.controller.phase,
    ...(episode instanceof Episode && episode.controller instanceof TeleopController && {
      teleop: episode.controller.state(),
    }),
    comparison: slot.comparison,
  };
}
function reset(session: Session, source?: Recording, targetMode?: WorkspaceMode) {
  const slotMode: WorkspaceMode = source
    ? 'replay'
    : (targetMode ?? (session.policy.id === 'teleop' ? 'teleop' : 'evaluation'));
  const world = source
    ? replayWorld!
    : slotMode === 'agent'
      ? (agentWorld ??= liveWorld.independentState(liveWorld.spec))
      : slotMode === 'teleop'
        ? (teleopWorld ??= liveWorld.independentState(liveWorld.spec))
        : liveWorld;
  const { policy, actions: commands } = session;
  // A recording from another engine plays back its samples. Any other is driven again by its targets.
  const episode = source?.physics
    ? new Playback(world, source)
    : source
      ? replayEpisode(world, source)
      : openEpisode(world, session.task, session.seed, {
          policy: policy.id === 'teacher' || policy.id === 'teleop' || isRemotePolicy(policy) ? policy : undefined,
          actions: commands && { format: 'ymir-actions@1', kind: 'joint', commands },
          horizonTicks: session.horizonTicks,
          unlimited: session.unlimited,
          endAfterSuccess: session.endAfterSuccess,
          capture: true,
          gloveGrip,
        });
  pause();
  const activity = source
    ? recordedActivity(world.spec, session.horizonTicks, source.samples, source.issued)
    : emptyActivity(session.unlimited ? 18000 : session.horizonTicks);
  const slot: Workspace = { mode: slotMode, session, source, episode, activity };
  if (episode instanceof Episode) episode.onSample = () => note(slot);
  note(slot);
  active = slot;
  workspaces[slotMode] = active;
  return active;
}
function note({ session, episode, activity }: Workspace) {
  recordActivity(activity, episode.world.spec, episode.tick, episode.commanded(), episode.world.joints(), !!session.unlimited);
}
function show(id: number, slot?: Workspace) {
  if (!slot) return send(id, { type: 'empty' });
  const world = slot.episode.world;
  if (presented !== world.spec) {
    // Stations built in the same registry share the meshes and geom order. Frames carry the mount offset.
    const current = Object.values(installed);
    if (
      presented.packageSha256 !== world.spec.packageSha256 &&
      !(current.includes(presented) && current.includes(world.spec))
    )
      publishGeometry(0, world);
    presented = world.spec;
  }
  let scene: SceneGeometry | undefined;
  if (presentedModel !== world.model) {
    const geometry = readGeometry(world, packageVisuals.get(world.spec.packageSha256), true);
    drawable = [...fixed, ...geometry.shapes.map((s) => s.id)];
    presentedModel = world.model;
    scene = { ...geometry, tableTopM: tableOf(world.ground).tableTopM, objects: world.objects.map((o) => o.name) };
  }
  const reply = {
    type: 'session',
    session: slot.session,
    spec: world.spec,
    frame: frame(slot),
    workspace: slot.mode,
    scene,
  } as const;
  send(id, reply, buffers(scene));
}
const buffers = (geometry?: Geometry) => [
  ...(geometry?.surfaces.flatMap((s) => [s.vertices.buffer, s.normals.buffer, ...(s.uvs ? [s.uvs.buffer] : [])]) ?? []),
  ...(geometry?.textures.map((t) => t.pixels.buffer) ?? []),
  ...(geometry?.skins?.flatMap((s) => [s.bind, s.vertices, s.normals, s.uvs, s.faces, s.influences, s.weights].map((a) => a.buffer)) ?? []),
];
// The robot's shapes. The scene's environment and objects follow with the next session.
function publishGeometry(id: number, world: Physics) {
  const geometry = readGeometry(world, packageVisuals.get(world.spec.packageSha256));
  // A frame holds the pose of each shape and then of each skin's bones, and the commanded pose of those a joint moves.
  const skins = geometry.skins ?? [];
  drawable = fixed = [...geometry.shapes.map((s) => s.id), ...skins.flatMap((s) => s.bones)];
  jointed = [
    ...geometry.shapes.filter((s) => s.joint !== undefined).map((s) => s.id),
    ...skins.flatMap((s) => s.bones.filter((_, b) => s.joints[b] !== undefined)),
  ];
  presented = world.spec;
  presentedModel = undefined;
  send(id, { type: 'ready', spec: world.spec, geometry }, buffers(geometry));
}
// Drawn-only meshes of each loaded package.
const packageVisuals = new Map<string, Visuals>();
// The parts a world downloads up front: the robot's, any legacy monolithic object libraries, and the package's
// drawn meshes unless they are loaded. Per-object libraries fetch each object on demand when a scene uses it.
function packageFiles(spec: Workcell) {
  return [
    spec.partsFile,
    ...spec.libraries.flatMap((library) => (library.partsFile ? [library.partsFile] : [])),
    ...(packageVisuals.has(spec.packageSha256) ? [] : [spec.visualsFile]),
  ];
}
async function loadWorld(mj: Physics['mj'], spec: Workcell, files?: Promise<ArrayBuffer>[]) {
  const legacyCount = spec.libraries.filter((library) => library.partsFile).length;
  const [data, ...rest] = await Promise.all(
    files ?? packageFiles(spec).map((file) => fetchFile('./workcell/' + file).then((r) => r.arrayBuffer()))
  );
  const legacyByPath = new Map<string, Uint8Array<ArrayBuffer>>();
  let idx = 0;
  for (const library of spec.libraries) {
    if (library.partsFile) legacyByPath.set(library.partsFile, new Uint8Array(rest[idx++]));
  }
  const visuals = rest[legacyCount];
  if (visuals) {
    if ((await sha256(new Uint8Array(visuals))) !== spec.visualsSha256)
      throw new Error('Workcell visuals checksum mismatch');
    packageVisuals.set(spec.packageSha256, readVisuals(visuals));
  }
  const found = loadBuiltin(installation.scene);
  if (!found) throw new Error('Missing the scene of the installation');
  const source = {
    read: async (path: string) => {
      const preloaded = legacyByPath.get(path);
      if (preloaded) return preloaded;
      return new Uint8Array(await (await fetchFile('./workcell/' + path)).arrayBuffer());
    },
  };
  return Physics.compose(mj, spec, new Uint8Array(data), source, resolveScene(found.scene, found.load));
}
async function fetchFile(path: string) {
  const response = await fetch(new URL(path, host.location.href));
  if (!response.ok) throw new Error(`Unable to load ${path} (${response.status})`);
  return response;
}
// Downloads the first-load files together and reports bytes on the wire. A compressed response streams decoded
// bytes, so each file counts its decoded share of the encoded Content-Length.
function download(paths: string[]) {
  const files: { wire: number; decoded: number; read: number }[] = [];
  let reported = 0;
  const report = (force = false) => {
    const now = performance.now();
    if (files.length < paths.length || (!force && now - reported < 100)) return;
    reported = now;
    const known = files.every((f) => f.wire > 0 && f.decoded > 0);
    send(0, {
      type: 'progress',
      loaded: files.reduce((sum, f) => sum + (known ? (Math.min(f.read, f.decoded) / f.decoded) * f.wire : f.read), 0),
      total: known ? files.reduce((sum, f) => sum + f.wire, 0) : 0,
    });
  };
  return paths.map(async (path) => {
    const response = await fetchFile(path);
    const wire = Number(response.headers.get('content-length')) || 0;
    const file = { wire, decoded: Number(response.headers.get('x-decoded-length')) || wire, read: 0 };
    files.push(file);
    const chunks: Uint8Array[] = [];
    const reader = response.body!.getReader();
    for (let chunk = await reader.read(); !chunk.done; chunk = await reader.read()) {
      chunks.push(chunk.value);
      file.read += chunk.value.byteLength;
      report();
    }
    report(true);
    const bytes = new Uint8Array(file.read);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return bytes.buffer;
  });
}
async function handle(id: number, req: Request) {
  if (req.type === 'init') {
    const [registry, libraries, profile] = await Promise.all(
      ['stations', 'libraries', 'installation'].map(async (name) => (await fetchFile(`./workcell/${name}.json`)).json())
    );
    installation = readInstallation(profile);
    gloveGrip = chooseGloveGrip(req.gloveGrip, [], installation.defaultGloveGrip);
    // Every prepared station with the installation's library and the added ones, so a recording of another station
    // replays without another request.
    installed = {};
    const names = [installation.library, ...added];
    for (const [name, manifest] of Object.entries(registry as Record<string, unknown>)) {
      if (
        Object.hasOwn(installation.stations, name) &&
        isObject(libraries) &&
        names.every((id) => Object.hasOwn(libraries, id)) &&
        !('objects' in (manifest as object))
      )
        installed[name] = withLibraries(manifest, names.map((id) => libraries[id])) as Workcell;
    }
    const station = req.station ?? defaultStation(installation);
    readStationManifest(registry, station, installation, libraries, added);
    const spec = readWorkcell(installed[station], installation);
    const path = new URL('./mujoco.js', host.location.href).href;
    const [wasm, ...files] = download(['./mujoco.wasm', ...packageFiles(spec).map((file) => './workcell/' + file)]);
    const library = (await import(path)) as { default: typeof loadMuJoCo };
    liveWorld = await loadWorld(await library.default({ wasmBinary: await wasm }), spec, files);
    publishGeometry(id, liveWorld);
    return;
  }
  if (req.type === 'previewObjects') {
    await liveWorld.ensureObjects(req.names);
    const previews = readObjectPreviews(liveWorld, req.names);
    const transfers = [
      ...previews.flatMap((p) => buffers(p)),
      ...previews.map((p) => p.poses.buffer),
    ];
    send(id, { type: 'objectPreviews', previews }, transfers);
    return;
  }
  if (req.type === 'workspace') {
    pause();
    active = workspaces[req.mode];
    show(id, active);
    return;
  }
  if (req.type === 'load' || req.type === 'validateLoad') {
    const recorded = isObject(req.input) && 'format' in req.input;
    let spec = liveWorld.spec;
    if (recorded) {
      // The package and the libraries the recording ran on, which may be other builds than the station's.
      const paths = recordedManifestPaths(req.input, installation);
      const cached = Object.values(installed).find(
        (workcell) =>
          workcell.id === installation.id &&
          canonical(recordedManifestPaths({ workcell }, installation)) === canonical(paths)
      );
      const stored = async (path: string) => (await fetchFile('./workcell/' + path)).json();
      spec =
        cached ??
        readWorkcell(
          withLibraries(await stored(paths.manifest), await Promise.all(paths.libraries.map(stored))),
          installation
        );
    }
    const replay = recorded ? readRecording(req.input, spec, readTrace) : undefined;
    if (replay && req.horizonTicks !== undefined) throw new Error('Replay uses the recorded time limit');
    const task = replay ? taskOf(replay) : resolveTask(req.input, spec);
    const seed = req.seed ?? seedsOf(task)[0];
    if (!seedsOf(task).includes(seed)) throw new Error('Seed mismatch');
    const horizonTicks = checkedHorizon(req.horizonTicks ?? task.horizonTicks);
    const actions = replay || req.policy ? undefined : req.actions;
    if (actions) checkCommands(actions, horizonTicks, spec);
    const policy =
      replay?.policy ??
      (req.policy === 'remote-policy'
        ? stationPolicy(spec)
        : req.policy === 'teacher'
          ? req.teacherStyle === 'human'
            ? humanTeacherPolicy
            : policies.teacher
          : req.policy === 'teleop'
            ? manipulationPolicy
            : policies[actions?.length ? 'actions' : 'hold']);
    const unlimited = !replay && req.policy === 'teleop' && (req.unlimited ?? true);
    const prompt = replay ? replay.spec.prompt : instantiate(task, seed, horizonTicks).prompt,
      goal = replay ? replay.goal : goalOf(task, seed);
    if (req.type === 'validateLoad') {
      send(id, { type: 'validated' });
      return;
    }
    // A world holds the parts of one package and its libraries.
    const sameParts = (world?: Physics) => world !== undefined && partsKey(world.spec) === partsKey(spec);
    if (replay && (!sameParts(replayWorld) || replayWorld!.spec.station.id !== spec.station.id)) {
      const sameModel = [liveWorld, replayWorld].find(sameParts);
      const next = sameModel ? sameModel.independentState(spec) : await loadWorld(liveWorld.mj, spec);
      if (replayWorld) {
        releaseCommandState(replayWorld);
        replayWorld.close();
      }
      replayWorld = next;
    }
    // Each object's catalog asset, once however many instances of it the scene places.
    await (replay ? replayWorld! : liveWorld).ensureObjects(task.scene.objects);
    const trace = replay && traceOf(replay);
    show(
      id,
      reset(
        {
          task,
          seed,
          horizonTicks,
          ...(unlimited && { unlimited: true }),
          ...(!replay && !unlimited && goal && req.endAfterSuccess && { endAfterSuccess: req.endAfterSuccess }),
          replay: !!replay,
          policy,
          ...(prompt !== undefined && { prompt }),
          ...(goal && { goal }),
          ...(actions?.length && { actions }),
          physics: replay?.physics,
          model: trace?.model,
          marks: trace && [
            ...(trace.entry ? [trace.entry.startTick] : []),
            ...trace.blocks.map((block) => block.startTick),
          ],
        },
        replay,
        req.workspace
      )
    );
    return;
  }
  if (!active) throw new Error('Open a recording to replay it');
  const { session, episode, source } = active;
  if (req.type === 'target') {
    if (session.policy.id !== 'hold' && session.policy.id !== 'actions')
      throw new Error('Editing a target requires a run without a policy');
    if (source || timer || episode.done || req.command.tick !== episode.tick)
      throw new Error('Pause the active task to edit a target');
    const actions = setTarget(session.actions ?? [], req.command, liveWorld.spec, session.horizonTicks);
    const next = reset({ ...session, actions, policy: policies.actions });
    next.episode.advance(episode.tick);
    show(id, next);
    return;
  }
  if (req.type === 'teleop' || req.type === 'previewTeleop' || req.type === 'compileIR' || req.type === 'execIR' || req.type === 'streamLive') {
    if (!(episode instanceof Episode) || !(episode.controller instanceof TeleopController))
      throw new Error('Teleop commands require a teleop session');
    const tableTopM = episode.spec.scene.ground.surfaces[0].topM;
    const project = req.type === 'compileIR' || req.type === 'execIR'
      ? req.camera
        ? (u: number, v: number, h: number) => raycastHeadFromMat4(u, v, tableTopM + h, req.camera!, episode.world.spec)
        : undefined
      : undefined;
    if (req.type === 'compileIR') {
      const compiled = episode.controller.compileIR(req.program, { project });
      const poses = commandPoses(episode.world, jointed, compiled.previewJoints);
      send(
        id,
        {
          type: 'compiled',
          result: {
            ok: compiled.ok,
            sides: compiled.sides,
            estimatedDurationS: compiled.estimatedDurationS,
            diagnostics: compiled.diagnostics,
            resolvedCenters: compiled.resolvedCenters,
            previewHands: compiled.previewHands,
            poses,
          },
        },
        [poses.buffer],
      );
      return;
    }
    if (req.type === 'execIR') {
      episode.controller.submitIR(req.program, { project });
      send(id, { type: 'frame', frame: frame(active) });
      return;
    }
    if (req.type === 'streamLive') {
      episode.controller.streamLive(req.command);
      send(id, { type: 'frame', frame: frame(active) });
      return;
    }
    if (req.type === 'previewTeleop') {
      const { command, ...target } = episode.controller.preview(req.action, episode.world.joints());
      const poses = commandPoses(episode.world, jointed, command);
      send(id, { type: 'preview', hand: { ...target, poses } }, [poses.buffer]);
      return;
    }
    if (req.jog && active.mode === 'teleop') episode.controller.apply(readTeleopAction(req.action));
    else episode.controller.submit(req.action);
    send(id, { type: 'frame', frame: frame(active) });
    return;
  }
  if (req.type === 'record') {
    const recording =
      episode instanceof Episode
        ? episode.unlimited || req.partial || req.asActions
          ? episode.snapshot(req.trace, Boolean(req.asActions))
          : episode.recording(req.trace)
        : episode.recording();
    send(id, { type: 'record', recording });
    return;
  }
  if (req.type === 'append') {
    if (!(episode instanceof Episode)) throw new Error('A playback takes no actions');
    episode.append(req.commands, req.until);
  }
  if (req.type === 'reset') {
    show(id, reset(session, source, active.mode));
    return;
  }
  if (req.type === 'pause') pause();
  if (req.type === 'step') {
    pause();
    episode.advance(req.ticks);
  }
  if (req.type === 'play' && !timer && !episode.done) {
    if (isRemotePolicy(session.policy) && !source) throw new Error(`${brandLabel()} controls the Episode clock`);
    const start = performance.now(),
      initial = episode.tick,
      slot = active;
    timer = setInterval(() => {
      try {
        const due = initial + Math.floor(((performance.now() - start) * liveWorld.spec.physicsHz) / 1000);
        episode.advance(Math.min(40, Math.max(0, due - episode.tick)));
        if (episode.done) pause();
        send(0, { type: 'frame', frame: frame(slot) });
      } catch (error) {
        pause();
        send(0, { type: 'error', message: String(error) });
      }
    }, 1000 / 30);
  }
  send(id, { type: 'frame', frame: frame(active) });
}
let queue = Promise.resolve();
self.onmessage = (event: MessageEvent<{ id: number; request: Request }>) => {
  const { id, request } = event.data;
  queue = queue
    .then(() => handle(id, request))
    .catch((error) => {
      send(id, { type: 'error', message: error instanceof Error ? error.message : String(error) });
    });
};

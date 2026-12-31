import { dirname, resolve } from 'node:path';
import { assetOf, catalogEntry, fingerprint, InputError, type Vec3 } from '../../sim/contract';
import { goalSchemas } from '../../sim/goal';
import { rules } from '../../sim/rules';
import { resolveScene } from '../../sim/scene';
import { checkStart } from '../../task/check';
import { builtinScenes, resolveTask, robotOf, seedsOf, taskSchema } from '../../task/task';
import { installation, localManifest, localPhysics, root, saveNew, sceneLoader, workcellDir } from '../local';
import { seedList, type CliArgs, type CliHandler } from './common';

// `schema` and `inspect`: the JSON Schema of a task, and the installation as a station prepares it.
async function describe(args: CliArgs) {
  const { op, values, file } = args;
  if (file) throw new InputError('/arguments', 'Unexpected file argument');
  return op === 'schema' ? taskSchema : await localManifest(values.station);
}
// `rule`: the success rules, and the JSON Schema of one rule's goal.
async function rule(args: CliArgs) {
  const { file, extra } = args;
  const goals = goalSchemas().oneOf as { properties: { type: { const: string } } }[];
  if (file === 'list' && !extra.length)
    return { rules: goals.map((goal) => ({ type: goal.properties.type.const, builtIn: Object.hasOwn(rules, goal.properties.type.const) })) };
  const goal = goals.find((g) => g.properties.type.const === extra[0]);
  if (file !== 'schema' || extra.length !== 1 || !goal)
    throw new InputError('/arguments', 'Use rule list, or rule schema TYPE with a type that rule list gives');
  return { ...goal, definitions: taskSchema.definitions };
}
// `object`: the catalog objects of a station, and what each draws beside what it collides with.
async function object({ values, file, extra }: CliArgs) {
  const spec = await localManifest(values.station);
  if (file === 'list') {
    if (extra.length) throw new InputError('/arguments', 'Use object list [--station NAME] [--category ...] [--search QUERY]');
    const { listCatalogObjects, objectCategories } = await import('../../scene/builder');
    const category = (values.category ?? 'all') as (typeof objectCategories)[number];
    if (!objectCategories.includes(category)) {
      throw new InputError('/category', 'Choose ' + objectCategories.join(', '));
    }
    const objects = listCatalogObjects(spec, { category, search: values.search });
    return { station: spec.station.id, count: objects.length, objects };
  }
  const tolerance = Number(values.tolerance ?? 0.002);
  if (file !== 'check' || !(tolerance > 0 && tolerance < 1))
    throw new InputError('/arguments', 'Use object list or object check [NAME ...] with a tolerance in meters');
  const unknown = extra.find((name) => !spec.objects.some((entry) => entry.name === name));
  if (unknown) throw new InputError('/arguments', `Unknown object ${unknown}. inspect lists the catalog`);
  const args = [
    ...['uv', 'run', '--locked', '--project', root, 'python', resolve(root, 'scripts/check_objects.py')],
    ...spec.libraries.flatMap((library) => [
      '--parts',
      resolve(workcellDir, library.partsFile ?? `${library.packageSha256}/objects`),
    ]),
    ...['--tolerance', String(tolerance), ...extra],
  ];
  const child = Bun.spawn(args, { stdout: 'pipe', stderr: 'pipe' });
  const [output, diagnostic, code] = await Promise.all([
    new Response(child.stdout).text(),
    new Response(child.stderr).text(),
    child.exited,
  ]);
  if (code !== 0) throw new Error(diagnostic.trim() || 'The comparison of object shapes failed');
  const report: { objects: { name: string; findings: string[] }[] } = JSON.parse(output);
  return { ...report, flagged: report.objects.filter((o) => o.findings.length).map((o) => o.name) };
}
// `scene`: lists, inspects, validates, builds and checks scenes.
async function scene(args: CliArgs) {
  const { values, file, extra } = args;
  const load = sceneLoader(process.cwd());
  if (file === 'list' && !extra.length)
    return {
      scenes: Object.values(builtinScenes()).map((scene) => ({
        id: scene.id,
        ...(scene.extends && { extends: scene.extends }),
        objects: resolveScene(scene, load).objects.map((o) => o.name),
      })),
    };
  if (file === 'build') {
    if (extra.length) throw new InputError('/arguments', 'Use scene build with options (--place, --inside, --objects, --prompt, --out)');
    const spec = await localManifest(values.station);
    const {
      buildSandboxTask,
      clampXYToTable,
      extractSandboxObjects,
      findFreeSpot,
      instanceCounts,
      moveSandboxObject,
      nextInstanceName,
      placeInsideContainer,
      restingZ,
      validateSandboxObjects,
    } = await import('../../scene/builder');
    const { sceneGround, tableOf } = await import('../../sim/scene');

    const baseFound = load(installation().scene);
    if (!baseFound) throw new InputError('/scene', `Unknown installation scene ${installation().scene}`);
    let ground = sceneGround(resolveScene(baseFound.scene, baseFound.load));
    let currentObjects: import('../../scene/builder').SandboxObject[] = [];
    if (values.from) {
      const fromPath = resolve(values.from);
      const rawFrom = (await Bun.file(fromPath).exists()) ? await Bun.file(fromPath).json() : undefined;
      if (rawFrom?.episodes) {
        const fromTask = resolveTask(rawFrom, spec, sceneLoader(dirname(fromPath)));
        ground = sceneGround(fromTask.scene);
        currentObjects = extractSandboxObjects(fromTask, seedsOf(fromTask)[0]);
      } else {
        const fromScene = load(values.from);
        if (!fromScene) throw new InputError('/from', `Unknown task file or scene ${values.from}`);
        const resolved = resolveScene(fromScene.scene, fromScene.load);
        ground = sceneGround(resolved);
        const pseudo = buildSandboxTask(
          ground,
          resolved.objects
            .filter((o): o is typeof o & { positionM: Vec3 } => Array.isArray(o.positionM))
            .map((o) => ({
              name: o.name,
              ...(o.asset !== undefined && { asset: o.asset }),
              ...(o.color !== undefined && { color: o.color }),
              positionM: o.positionM,
              yawRad: o.yawRad ?? 0,
              ...(o.rollRad !== undefined && { rollRad: o.rollRad }),
              ...(o.pitchRad !== undefined && { pitchRad: o.pitchRad }),
              ...(o.jitterWith && { jitterWith: o.jitterWith }),
              ...(o.joints && { joints: o.joints }),
            })),
          spec,
        );
        currentObjects = extractSandboxObjects(pseudo, 0);
      }
    }

    const selectedAssets = values.objects
      ? values.objects
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean)
      : [];
    for (const name of selectedAssets) {
      if (!spec.objects.some((o) => o.name === name)) {
        throw new InputError('/objects', `Unknown catalog object "${name}". Run "object list" to see available objects`);
      }
    }

    let objects = [...currentObjects];
    let promptText = values['task-prompt'];
    let notes: string | undefined;
    let repaired: string[] = [];
    let skipped: { name: string; reason: string }[] = [];
    let id = values.id;

    if (values.prompt) {
      const { callVlmTurn, resolveHostVlmEndpoint } = await import('../vlm');
      const { readKey } = await import('../gateway');
      const apiKey = values['key-file'] ? await readKey(resolve(values['key-file'])) : undefined;
      const endpoint = await resolveHostVlmEndpoint('scene', {
        baseUrl: values['base-url'],
        model: values.model,
        apiKey,
      });
      if (!endpoint) {
        throw new InputError(
          '/vlm',
          'No VLM configured. Run "configure vlm --base-url URL --model MODEL" or pass --base-url and --model',
        );
      }
      const { readOpenAiChatStream, runSceneAgent } = await import('../../scene/compose');
      const composed = await runSceneAgent(
        {
          instruction: values.prompt,
          selectedAssets: selectedAssets.length ? selectedAssets : undefined,
          currentObjects: objects.length ? objects : undefined,
          spec,
          ground,
          id,
          model: endpoint.model,
        },
        async (messages, tools, callbacks) => {
          const response = await callVlmTurn(endpoint, messages, { tools, stream: true });
          return await readOpenAiChatStream(response, callbacks);
        },
        {
          onEvent: (ev) => {
            if (ev.type === 'tool_call') {
              console.error(`[scene-agent] ${ev.name}(${ev.summary})`);
            } else if (ev.type === 'tool_result') {
              console.error(`[scene-agent] -> ${ev.summary}`);
            }
          },
        },
      );
      objects = composed.objects;
      promptText = promptText ?? composed.prompt;
      notes = composed.notes;
      repaired = composed.repaired;
      skipped = composed.skipped;
      id = id ?? composed.task.id;
    } else {
      const { tableTopM } = tableOf(ground);
      // The first --place of a name the scene holds moves that object. Any other --place of a catalog object adds
      // an instance of it, so the same NAME given twice places two: NAME and NAME_2.
      const settled = new Set<string>();
      for (const rawPlace of values.place ?? []) {
        const at = rawPlace.indexOf('@');
        if (at <= 0) throw new InputError('/place', `Expected NAME@X,Y[,YAW_DEG], got "${rawPlace}"`);
        const name = rawPlace.slice(0, at).trim();
        const nums = rawPlace.slice(at + 1).split(',').map(Number);
        if (nums.length < 2 || nums.length > 3 || nums.some((n) => !Number.isFinite(n))) {
          throw new InputError('/place', `Expected numeric X,Y[,YAW_DEG] in "${rawPlace}"`);
        }
        const held = settled.has(name) ? undefined : objects.find((o) => o.name === name);
        const entry = held ? catalogEntry(spec, held) : spec.objects.find((o) => o.name === name);
        if (!entry) throw new InputError('/place', `Unknown catalog object "${name}"`);
        const yawRad = nums.length === 3 ? (nums[2] * Math.PI) / 180 : undefined;
        const moved = held && moveSandboxObject(objects, name, [nums[0], nums[1]], spec, ground, { yawRad, detachFromGroup: true });
        if (moved) {
          objects = moved.objects;
          settled.add(name);
          continue;
        }
        const instance = nextInstanceName(entry.name, objects);
        const [cx, cy] = clampXYToTable(entry, nums[0], nums[1], ground, yawRad);
        const z = restingZ(entry, tableTopM, yawRad);
        objects.push({
          name: instance,
          ...(instance !== entry.name && { asset: entry.name }),
          positionM: [cx, cy, z],
          yawRad: yawRad ?? 0,
        });
        settled.add(instance);
      }
      // --objects asks for as many instances of a catalog object as it names it, counting those the scene holds.
      const asked = new Map<string, number>();
      for (const name of selectedAssets) {
        asked.set(name, (asked.get(name) ?? 0) + 1);
        if ((instanceCounts(objects).get(name) ?? 0) >= asked.get(name)!) continue;
        const entry = spec.objects.find((o) => o.name === name)!;
        const spot = findFreeSpot(entry, objects, spec, ground, undefined, 0, { name: nextInstanceName(name, objects) });
        if (!spot) throw new InputError('/objects', `Could not find free space on table for "${name}"`);
        objects.push(spot);
      }
      for (const rawInside of values.inside ?? []) {
        const sep = rawInside.indexOf(':');
        if (sep <= 0 || sep === rawInside.length - 1) {
          throw new InputError('/inside', `Expected ITEM:CONTAINER, got "${rawInside}"`);
        }
        const item = rawInside.slice(0, sep).trim();
        const container = rawInside.slice(sep + 1).trim();
        const placed = placeInsideContainer(item, container, objects, spec, ground);
        if (!placed.ok) throw new InputError('/inside', placed.error);
        objects = placed.objects;
      }
    }

    const check = validateSandboxObjects(objects, spec, ground);
    if (!check.ok) throw new InputError('/scene', check.error);

    const task = buildSandboxTask(ground, objects, spec, { id, prompt: promptText });
    if (values.out) await saveNew(resolve(values.out), JSON.stringify(task, null, 2) + '\n');
    return {
      valid: true,
      station: spec.station.id,
      ...(values.out && { out: resolve(values.out) }),
      id: task.id,
      objects,
      ...(task.prompt && { prompt: task.prompt }),
      ...(notes && { notes }),
      ...(repaired.length > 0 && { repaired }),
      ...(skipped.length > 0 && { skipped }),
      task,
    };
  }
  if (file === 'check') {
    const seeds = seedList(values.seeds),
      ticks = Number(values.ticks ?? 1200);
    if (!extra.length || !Number.isSafeInteger(ticks) || ticks < 1 || seeds?.some((seed) => !Number.isSafeInteger(seed) || seed < 0))
      throw new InputError('/arguments', 'Use scene check FILE.json [FILE.json ...] with seeds FROM-TO and a number of ticks');
    const spec = await localManifest(values.station),
      world = await localPhysics(spec);
    try {
      const tasks = [];
      for (const path of extra) {
        // A task file, or a scene by name or file, which is checked as a task that only sets it.
        const input = (await Bun.file(path).exists()) ? await Bun.file(path).json() : undefined,
          found = input?.episodes ? undefined : load(path);
        if (!input && !found) throw new InputError('/arguments', `Unknown task file or scene ${path}`);
        const scene = found && resolveScene(found.scene, found.load),
          stated = scene ? { schemaVersion: 1, id: scene.id ?? 'scene', robot: robotOf(spec), scene, episodes: { seeds: [0] } } : input;
        // Only a task that lists bare seeds takes others: one that poses each episode keeps its own.
        if (seeds && Array.isArray(stated.episodes)) throw new InputError('/seeds', `${path} poses each of its episodes`);
        const task = resolveTask(seeds ? { ...stated, episodes: { seeds } } : stated, spec, sceneLoader(dirname(resolve(path))));
        tasks.push({ file: path, ...checkStart(world, task, seedsOf(task), ticks) });
      }
      return { tasks, flagged: tasks.filter((t) => t.findings.length || t.objects.some((o) => o.findings.length)).map((t) => t.file) };
    } finally {
      world.close();
    }
  }
  if (file !== 'validate' && file !== 'inspect' || extra.length !== 1)
    throw new InputError('/arguments', 'Use scene list, scene inspect NAME|FILE.json, scene validate FILE.json or scene check FILE.json ...');
  const found = load(extra[0]);
  if (!found) throw new InputError('/scene', `Unknown scene ${extra[0]}`);
  const scene = resolveScene(found.scene, found.load);
  if (file === 'inspect') return { scene, sceneSha256: await fingerprint(scene) };
  // A scene is checked as a task that only sets it: every object is the station's, and those the scene places start
  // apart on the surface. Objects it leaves to the episodes are checked with the task that poses them.
  const spec = await localManifest(values.station);
  const unknown = scene.objects.find((o) => !catalogEntry(spec, o));
  if (unknown) throw new InputError('/scene/objects', `Unknown object ${assetOf(unknown)}. The workcell lists its objects`);
  if (scene.objects.every((o) => o.positionM))
    resolveTask({ schemaVersion: 1, id: 'scene', robot: robotOf(spec), scene, episodes: { seeds: [0] } }, spec, load);
  return { valid: true, station: spec.station.id, sceneSha256: await fingerprint(scene), scene };
}
export const handlers: Record<string, CliHandler> = { schema: describe, inspect: describe, rule, object, scene };

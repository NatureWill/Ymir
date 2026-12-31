import { resolve } from 'node:path';
import { remotePolicyBrand } from '../../policy/remote-policy/registry';
import { humanTeacherPolicy, InputError, policies, type Vec3 } from '../../sim/contract';
import { isViewportRenderer, viewportRenderers } from '../../web/viewport';
import { saveNew } from '../local';
import { getOfflineRenderer, offlineRenderers, policyRenderers } from '../render-registry';
import { assembleEpisodes, type CliArgs, type CliHandler } from './common';

// `renderer inspect`: the browser's graphics and the renderers a program registered.
async function renderer(args: CliArgs) {
  const { file } = args;
  if (file !== 'inspect') throw new InputError('/arguments', 'Use renderer inspect');
  const { inWorkbench } = await import('../browser');
  const browser = await inWorkbench((page) =>
    page.evaluate(async () => {
      const adapter = await navigator.gpu?.requestAdapter();
      return {
        agent: navigator.userAgent,
        webgl: !!document.createElement('canvas').getContext('webgl2'),
        webgpu: !!adapter,
        vendor: adapter?.info.vendor,
      };
    })
  );
  // What a program registered beside the workbench's view, each offline renderer with what it reports of itself.
  const offline = Object.fromEntries(
    await Promise.all(offlineRenderers().map(async (id) => [id, (await getOfflineRenderer(id)!.inspect?.()) ?? {}]))
  );
  return {
    browser,
    viewportRenderers,
    ...(offlineRenderers().length && { offlineRenderers: offline }),
    ...(policyRenderers().length && { policyRenderers: policyRenderers() }),
  };
}
// `render`: a recording drawn with a registered offline renderer.
async function render(args: CliArgs) {
  const { values, file } = args;
  const renderer = values.renderer === undefined ? undefined : getOfflineRenderer(values.renderer);
  const size = (value: string | undefined) => (value === undefined ? undefined : Number(value));
  const [width, height] = [size(values.width), size(values.height)];
  if (
    !file ||
    !renderer ||
    [width, height].some((n) => n !== undefined && !(Number.isSafeInteger(n) && n >= 1 && n <= 8192))
  )
    throw new InputError(
      '/arguments',
      `Use render RECORDING.json --renderer ${offlineRenderers().join('|')} with a width and a height up to 8192`
    );
  if (!(await Bun.file(file).exists())) throw new InputError('/recording', `No recording at ${file}`);
  return renderer.render(resolve(file), {
    ...(values.out !== undefined && { out: resolve(values.out) }),
    ...(width !== undefined && { width }),
    ...(height !== undefined && { height }),
    ...(values.view !== undefined && { view: values.view }),
    ...(values.look !== undefined && { look: values.look }),
  });
}
// `bench-view`: the workbench's presentation measured in Chrome.
async function benchView(args: CliArgs) {
  const { values, file } = args;
  if (file || !values.task || !values.out || !isViewportRenderer(values.renderer))
    throw new InputError(
      '/arguments',
      'Supply --task, --out and --renderer ' + viewportRenderers.join('|'),
    );
  const { benchView } = await import('../bench-view');
  return benchView(
    values.renderer,
    values.task,
    values.out,
    Number(values.width ?? 1920),
    Number(values.height ?? 1080),
    Number(values.rounds ?? 5),
    Number(values.seed ?? 42),
  );
}
// `capture`: one frame of the workbench after some ticks of a run, or the frames at several ticks as one image.
async function capture(args: CliArgs) {
  const { values, gloveGrip } = args;
  const brand = remotePolicyBrand();
  const { spec, task, horizonTicks, taskHash, seeds, ticks, chosen, style, actions } = await assembleEpisodes(args);
  if (chosen === 'remote-policy') throw new InputError('/policy', `Use run to capture a ${brand.label} sensor trace`);
  if (!values.out || seeds.length !== 1)
    throw new InputError('/arguments', 'Supply --out and select one seed');
  const view = values.view ?? 'head';
  if (view !== 'orbit' && view !== 'head') throw new InputError('/view', 'Choose head or orbit');
  let pose: { eye: Vec3; lookAt: Vec3 } | undefined;
  if (values.eye !== undefined || values['look-at'] !== undefined) {
    const vector = (s: string | undefined): Vec3 => {
      const parts = s?.split(',') ?? [];
      if (parts.length !== 3 || parts.some((v) => v.trim() === '' || !Number.isFinite(Number(v))))
        throw new InputError(
          '/pose',
          'Supply three finite comma-separated coordinates for both eye and look-at'
        );
      return parts.map(Number) as Vec3;
    };
    pose = { eye: vector(values.eye), lookAt: vector(values['look-at']) };
    if (view !== 'orbit' || pose.eye.every((v, i) => v === pose!.lookAt[i]))
      throw new InputError(
        '/pose',
        'Custom poses require the orbit view and distinct eye and look-at points'
      );
  }
  const backend = values['viewport-renderer'];
  const width = Number(values.width ?? 1920),
    height = Number(values.height ?? 1080);
  if (
    backend !== undefined ||
    values.width !== undefined ||
    values.height !== undefined
  ) {
    if (
      view !== 'orbit' ||
      values.strip !== undefined ||
      !isViewportRenderer(backend) ||
      ![width, height].every((n) => Number.isSafeInteger(n) && n >= 1 && n <= 4096) ||
      width * height > 9000000
    )
      throw new InputError(
        '/viewport-renderer',
        'Choose an explicit renderer for one orbit image up to 4096 per side and 9 MP',
      );
  }
  const strip = values.strip?.split(',').map(Number);
  if (strip && (!strip.length || strip.some((t, i) => !Number.isSafeInteger(t) || t < (strip[i - 1] ?? 0) || t > horizonTicks)))
    throw new InputError('/strip', 'Expected ticks within the episode, in rising order');
  const { inWorkbench } = await import('../browser');
  const frame = await inWorkbench(
    (page) =>
      page.evaluate(
        async ({ task, seed, ticks, view, pose, policy, style, horizonTicks, actions, strip, hz, backend, width: outputWidth, height: outputHeight }) => {
          const app = window.ymir!;
          await app.load(task, seed, policy, horizonTicks, actions, style);
          if (!strip) {
            await app.step(ticks);
            if (backend) return app.orbitCapture(backend, outputWidth, outputHeight, pose);
            return app.capture(view, pose);
          }
          // The frames in rows of four, each at most 480 pixels wide, with its time and phase in a corner.
          const frames = [];
          for (const tick of strip) {
            await app.step(tick - app.state().sample.tick);
            const image = new Image();
            image.src = app.capture(view, pose).png;
            await image.decode();
            frames.push({ image, tick, phase: app.state().phase });
          }
          const { width, height } = frames[0].image,
            scale = Math.min(1, 480 / width),
            w = Math.round(width * scale),
            h = Math.round(height * scale),
            columns = Math.min(4, frames.length);
          const canvas = document.createElement('canvas');
          canvas.width = columns * w;
          canvas.height = Math.ceil(frames.length / columns) * h;
          const context = canvas.getContext('2d')!;
          context.font = '14px sans-serif';
          frames.forEach(({ image, tick, phase }, n) => {
            const x = (n % columns) * w,
              y = Math.floor(n / columns) * h,
              label = `${(tick / hz).toFixed(2)} s${phase ? ' · ' + phase : ''}`;
            context.drawImage(image, x, y, w, h);
            context.fillStyle = 'rgba(0, 0, 0, 0.65)';
            context.fillRect(x, y, context.measureText(label).width + 12, 22);
            context.fillStyle = 'white';
            context.fillText(label, x + 6, y + 16);
          });
          return { tick: strip.at(-1)!, png: canvas.toDataURL('image/png'), projection: undefined };
        },
        {
          ...{ task, seed: seeds[0], ticks, view: view as 'orbit' | 'head', pose, policy: chosen, style, horizonTicks, actions },
          ...{ strip, hz: spec.physicsHz, backend, width, height },
        }
      ),
    undefined,
    spec.station.id,
    gloveGrip ?? 'off'
  );
  await saveNew(values.out, Buffer.from(frame.png.split(',')[1], 'base64'));
  return {
    file: values.out,
    taskHash,
    seed: seeds[0],
    policy: style === 'human' ? humanTeacherPolicy : policies[chosen === 'teacher' ? chosen : actions ? 'actions' : 'hold'],
    ...(gloveGrip && { gloveGrip }),
    tick: frame.tick,
    ...(strip && { ticks: strip }),
    modelSha256: spec.modelSha256,
    station: spec.station,
    camera: frame.projection,
    ...(backend && { backend }),
    calibration: view === 'head' ? spec.camera.calibration : undefined,
  };
}
export const handlers: Record<string, CliHandler> = { renderer, render, 'bench-view': benchView, capture };

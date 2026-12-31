import { dirname, resolve } from 'node:path';
import { catalogEntry, InputError } from '../../sim/contract';
import { resolveTask, seedsOf, withTaskPrompt } from '../../task/task';
import { localManifest, saveNew, sceneLoader } from '../local';
import type { CliArgs, CliHandler } from './common';

// `prompt rewrite`: a task prompt rewritten from a first-frame head-camera image by the configured VLM.
async function prompt(args: CliArgs) {
  const { values, file, extra } = args;
  if (file !== 'rewrite' || extra.length > 1) {
    throw new InputError('/arguments', 'Use prompt rewrite [TASK.json] [--prompt TEXT] [--image FILE] [--style concise|dense]');
  }
  const { isRewriteStyle, rewriteStyles, runPromptRewriteAgent } = await import('../../vlm/prompt-rewrite');
  const { readOpenAiChatStream } = await import('../../vlm/stream');
  const { callVlmTurn, resolveHostVlmEndpoint } = await import('../vlm');
  const { readKey } = await import('../gateway');

  const style = values.style ?? 'concise';
  if (!isRewriteStyle(style)) {
    throw new InputError('/style', 'Choose ' + rewriteStyles.join(', '));
  }
  const apiKey = values['key-file'] ? await readKey(resolve(values['key-file'])) : undefined;
  const endpoint = await resolveHostVlmEndpoint('rewrite', {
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

  const taskPath = extra[0] ? resolve(extra[0]) : undefined;
  let rawTask: unknown;
  let resolvedTask: ReturnType<typeof resolveTask> | undefined;
  let sceneObjects: import('../../vlm/prompt-rewrite').RewriteSceneObject[] | undefined;
  let draftPrompt = values.prompt ?? '';
  let spec: Awaited<ReturnType<typeof localManifest>> | undefined;
  let chosenSeed = 0;

  if (taskPath) {
    spec = await localManifest(values.station);
    rawTask = await Bun.file(taskPath).json();
    resolvedTask = resolveTask(rawTask, spec, sceneLoader(dirname(taskPath)));
    const availableSeeds = seedsOf(resolvedTask);
    chosenSeed = values.seed !== undefined ? Number(values.seed) : availableSeeds[0];
    if (!Number.isSafeInteger(chosenSeed)) throw new InputError('/seed', 'Expected an integer seed');
    if (!draftPrompt && resolvedTask.prompt) draftPrompt = resolvedTask.prompt;
    const { extractSandboxObjects } = await import('../../scene/builder');
    sceneObjects = extractSandboxObjects(resolvedTask, chosenSeed).map((o) => ({
      name: o.name,
      positionM: o.positionM,
      isContainer: Boolean(catalogEntry(spec!, o)?.interiorM),
    }));
  }

  let imageBase64 = '';
  let mimeType: 'image/jpeg' | 'image/png' = 'image/jpeg';
  if (values.image) {
    const imgPath = resolve(values.image);
    const bytes = await Bun.file(imgPath).bytes();
    mimeType = imgPath.toLowerCase().endsWith('.png') ? 'image/png' : 'image/jpeg';
    imageBase64 = Buffer.from(bytes).toString('base64');
  } else if (resolvedTask && spec) {
    const { inWorkbench } = await import('../browser');
    const captured = await inWorkbench(
      (page) =>
        page.evaluate(
          async ({ task, seed }) => {
            const app = window.ymir!;
            await app.load(task, seed);
            return app.capture('head');
          },
          { task: resolvedTask, seed: chosenSeed },
        ),
      undefined,
      spec.station.id,
    );
    mimeType = 'image/png';
    imageBase64 = captured.png.split(',')[1] ?? '';
  } else {
    throw new InputError('/image', 'Supply TASK.json or --image FILE.jpg|png');
  }

  const result = await runPromptRewriteAgent(
    {
      prompt: draftPrompt,
      imageBase64,
      mimeType,
      style,
      sceneObjects,
      model: endpoint.model,
    },
    async (messages, tools, callbacks) => {
      const response = await callVlmTurn(endpoint, messages, { tools, stream: true });
      return await readOpenAiChatStream(response, callbacks);
    },
    {
      onEvent: (ev) => {
        if (ev.type === 'tool_call') console.error(`[prompt-rewrite] ${ev.name}(${ev.summary})`);
        else if (ev.type === 'tool_result') console.error(`[prompt-rewrite] -> ${ev.summary}`);
      },
    },
  );

  if (values.out && resolvedTask && result.status === 'ready' && result.prompt) {
    const updated = withTaskPrompt(resolvedTask, result.prompt);
    await saveNew(resolve(values.out), JSON.stringify(updated, null, 2) + '\n');
  }

  return {
    ...result,
    ...(values.out && resolvedTask && result.status === 'ready' && { out: resolve(values.out) }),
  };
}
export const handlers: Record<string, CliHandler> = { prompt };

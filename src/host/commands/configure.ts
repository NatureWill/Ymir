import { resolve } from 'node:path';
import { remotePolicyBrand } from '../../policy/remote-policy/registry';
import { defaultStation, InputError, readStation } from '../../sim/contract';
import { isViewportRenderer, viewportRenderers } from '../../web/viewport';
import { installation } from '../local';
import { configuredGateway, type CliArgs, type CliHandler } from './common';

// `configure` and `models`: the saved gateway of the remote policy and the models its key may call, and the saved
// VLM endpoint with the model of each of its roles.
async function configure(args: CliArgs) {
  const { op, values, file, extra, statedOrigin } = args;
  const brand = remotePolicyBrand();
  if (op === 'configure' && file === 'vlm') {
    if (extra.length > 1) throw new InputError('/arguments', 'Unexpected extra argument');
    const sub = extra[0];
    const vlm = await import('../vlm');
    const { vlmRoles } = await import('../../vlm/config');
    if (sub === 'show') {
      const saved = await vlm.savedVlmConfig();
      return { configFile: vlm.vlmConfigFile(), ...(await vlm.publicVlmConfig(saved)) };
    }
    if (sub === 'clear') {
      return vlm.clearVlmConfig();
    }
    if (sub === 'role') {
      if (!values.role) throw new InputError('/role', `Supply --role ${vlmRoles.join('|')}`);
      return vlm.assignVlmRoleModel(values.role, values.model);
    }
    if (sub === 'test') {
      const saved = await vlm.savedVlmConfig();
      if (!saved) {
        throw new InputError('/configure', 'Configure VLM first with configure vlm --base-url URL --model MODEL');
      }
      const apiKey = await vlm.resolveConfigSecret(saved);
      const started = performance.now();
      const models = await vlm.listVlmModels(saved.baseUrl, apiKey);
      return {
        baseUrl: saved.baseUrl,
        model: saved.model,
        hasServerKey: Boolean(apiKey),
        elapsedMs: Math.round(performance.now() - started),
        models,
      };
    }
    if (sub !== undefined) throw new InputError('/arguments', 'Use configure vlm [show|test|role|clear]');
    if (!values['base-url'] || !values.model) {
      throw new InputError('/configure', 'Supply --base-url URL and --model MODEL');
    }
    return vlm.configureVlm({
      baseUrl: values['base-url'],
      model: values.model,
      keyFile: values['key-file'],
      keyEnv: values['key-env'],
      reasoning: values.reasoning,
      serviceTier: values['service-tier'],
      check: !values['no-check'],
    });
  }
  if (file || extra.length) throw new InputError('/arguments', 'Unexpected file argument');
  if (
    values['key-env'] ||
    values['base-url'] ||
    values.model ||
    values.role ||
    values.reasoning ||
    values['service-tier'] ||
    values['no-check']
  )
    throw new InputError('/arguments', 'Use configure vlm ... for VLM options');
  const { configFile, gatewayOrigin, listModels, readKey, saveGateway } = await import('../gateway');
  if (op === 'models') {
    const config = await configuredGateway();
    return { origin: config.origin, models: await listModels(config.origin, await readKey(config.keyFile)) };
  }
  const origin = statedOrigin,
    keyFile = values['key-file'];
  if (!origin || !keyFile) throw new InputError('/configure', `Supply --${brand.id}-origin and --key-file`);
  const config = { origin: gatewayOrigin(origin), keyFile: resolve(keyFile) };
  const models = await listModels(config.origin, await readKey(config.keyFile));
  await saveGateway(config);
  return { configFile: configFile(), ...config, models };
}
// `serve`: the workbench server, which relays the remote policy and the VLM through the configured endpoints.
async function serve(args: CliArgs) {
  const { values, file, statedOrigin } = args;
  const brand = remotePolicyBrand();
  const viewport = values['viewport-renderer'];
  if (viewport !== undefined && !isViewportRenderer(viewport))
    throw new InputError('/viewport-renderer', 'Choose ' + viewportRenderers.join(', '));
  const origin = statedOrigin,
    key = values['key-file'],
    port = Number(values.port ?? 4316);
  if (file || Boolean(origin) !== Boolean(key) || !Number.isInteger(port) || port < 0 || port > 65535)
    throw new InputError(
      '/serve',
      `Supply a valid port and both --${brand.id}-origin and --key-file for the relay`
    );
  const { gatewayOrigin, readKey, savedGateway } = await import('../gateway');
  const saved = origin && key ? { origin, keyFile: key } : await savedGateway();
  const config = saved && { origin: gatewayOrigin(saved.origin), key: await readKey(saved.keyFile) };
  const { resolveServerVlmConfig } = await import('../vlm');
  const {
    agentReasoningLevels,
    agentServiceTiers,
    isAgentReasoningLevel,
    isAgentServiceTier,
  } = await import('../../vlm/config');
  if (values.reasoning !== undefined && !isAgentReasoningLevel(values.reasoning)) {
    throw new InputError('/reasoning', `Expected one of ${agentReasoningLevels.join(', ')}`);
  }
  if (values['service-tier'] !== undefined && !isAgentServiceTier(values['service-tier'])) {
    throw new InputError('/service-tier', `Expected one of ${agentServiceTiers.join(', ')}`);
  }
  const vlmConfig = await resolveServerVlmConfig({
    baseUrl: values['vlm-base-url'],
    model: values['vlm-model'],
    keyFile: values['vlm-key-file'],
    keyEnv: values['vlm-key-env'],
    reasoning: values.reasoning,
    serviceTier: values['service-tier'],
  });
  const { build, dist } = await import('../build');
  const { serve } = await import('../serve');
  const { skillUrl } = await import('../../agent/skill');
  const station = readStation(values.station ?? defaultStation(installation()), installation());
  await build();
  const server = serve(port, dist, config, undefined, vlmConfig);
  const url = new URL(server.url);
  if (viewport) url.searchParams.set('renderer', viewport);
  if (values.station) url.searchParams.set('station', station);
  // The page chooses the same grip without the option, so only a stated one is passed on.
  if (values['glove-grip'] !== undefined) url.searchParams.set('gloveGrip', values['glove-grip']);
  const mcpUrl = `http://127.0.0.1:${server.port}/mcp`;
  return {
    url: url.href,
    mcpUrl,
    skillUrl: skillUrl(mcpUrl),
    [`${brand.traceKey}Origin`]: config?.origin ?? null,
    vlmBaseUrl: vlmConfig?.baseUrl ?? null,
    vlmModel: vlmConfig?.model ?? null,
  };
}
export const handlers: Record<string, CliHandler> = { configure, models: configure, serve };

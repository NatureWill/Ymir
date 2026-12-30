import type { ServerWebSocket } from 'bun';
import { resolve, sep } from 'node:path';
import { skillUrl } from '../agent/skill';
import { remotePolicyRoutePrefixes } from '../policy/remote-policy/registry';
import { modelRoute } from '../policy/remote-policy/wire';
import { createAgentHost, type AgentWsData } from './agent-host';
import { build, dist } from './build';
import { serverRoutes, type ExtraRoutes } from './cli-registry';
import { GatewayError, listModels, relay, type Peer, type RelayConfig } from './gateway';
import { handleVlmRoute, resolveServerVlmConfig, type ServerVlmConfig } from './vlm';

export type { ExtraRoutes };

type ServeWsData = ({ kind: 'remote-policy' } & Peer) | AgentWsData;

export function serve(
  port: number,
  directory = dist,
  config?: RelayConfig,
  extra?: ExtraRoutes,
  vlm?: ServerVlmConfig,
  options?: { mcp?: 'workbench' | 'session' | 'none' },
) {
  let boundPort = port;
  const mcp = options?.mcp ?? 'workbench';
  const agentHost = createAgentHost(() => boundPort, { vlm, mcp });
  const server = Bun.serve<ServeWsData>({
    port,
    hostname: '127.0.0.1',
    idleTimeout: 255,
    websocket: {
      idleTimeout: 0,
      maxPayloadLength: relay.maxPayloadLength,
      backpressureLimit: relay.backpressureLimit,
      closeOnBackpressureLimit: relay.closeOnBackpressureLimit,
      open(ws: ServerWebSocket<ServeWsData>) {
        if (ws.data.kind === 'remote-policy') return relay.open(ws as unknown as ServerWebSocket<Peer>);
        return agentHost.ws.open(ws as ServerWebSocket<AgentWsData>);
      },
      message(ws: ServerWebSocket<ServeWsData>, message: string | Buffer) {
        if (ws.data.kind === 'remote-policy') return relay.message(ws as unknown as ServerWebSocket<Peer>, message);
        return agentHost.ws.message(ws as ServerWebSocket<AgentWsData>, message);
      },
      close(ws: ServerWebSocket<ServeWsData>) {
        if (ws.data.kind === 'remote-policy') return relay.close(ws as unknown as ServerWebSocket<Peer>);
        return agentHost.ws.close(ws as ServerWebSocket<AgentWsData>);
      },
    },
    async fetch(request, server) {
      boundPort = Number(server.port || port);
      const host = request.headers.get('host');
      const local = new URL(String(server.url));
      if (host !== local.host && host !== 'localhost' + local.host.slice(local.hostname.length))
        return new Response(null, { status: 403 });
      const url = new URL(request.url);
      // The routes this server was given, then those a program registered for every server.
      for (const routes of [extra, serverRoutes()]) {
        const handled = await routes?.(request, url);
        if (handled) return handled;
      }
      if (mcp === 'workbench' && url.pathname === '/mcp') return agentHost.mcp.fetch(request);
      const agentReply = await agentHost.handleHttp(request, url, host, (req, data) => server.upgrade(req, { data }));
      if (agentReply === 'upgraded') return;
      if (agentReply) return agentReply;
      const vlmReply = await handleVlmRoute(request, url, host, Number(local.port || 80), fetch, vlm);
      if (vlmReply) return vlmReply;
      if (url.pathname === '/local-llm') {
        const origin = request.headers.get('origin');
        if (origin && origin !== 'http://' + host) return new Response(null, { status: 403 });
        if (request.method !== 'GET' && request.method !== 'POST') return new Response(null, { status: 405 });
        const rawTarget = url.searchParams.get('target') ?? '';
        let target: URL;
        try {
          target = new URL(rawTarget);
        } catch {
          return new Response('Invalid target URL', { status: 400 });
        }
        const loopback =
          target.hostname === '127.0.0.1' || target.hostname === 'localhost' || target.hostname === '[::1]';
        const allowedPath = /\/(models|chat\/completions)$/.test(target.pathname);
        if (target.protocol !== 'http:' || !loopback || !allowedPath || target.port === String(server.port)) {
          return new Response('Only local loopback OpenAI endpoints are allowed', { status: 403 });
        }
        const fwdHeaders: Record<string, string> = {};
        const auth = request.headers.get('authorization');
        if (auth) fwdHeaders.authorization = auth;
        const ct = request.headers.get('content-type');
        if (ct) fwdHeaders['content-type'] = ct;
        const accept = request.headers.get('accept');
        if (accept) fwdHeaders.accept = accept;
        try {
          const upstream = await fetch(target.toString(), {
            method: request.method,
            headers: fwdHeaders,
            ...(request.method === 'POST' ? { body: await request.arrayBuffer() } : {}),
            signal: request.signal,
          });
          const resHeaders = new Headers();
          const upCt = upstream.headers.get('content-type');
          if (upCt) resHeaders.set('content-type', upCt);
          resHeaders.set('cache-control', 'no-store');
          return new Response(upstream.body, { status: upstream.status, headers: resHeaders });
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          return Response.json({ error: msg }, { status: 502, headers: { 'Cache-Control': 'no-store' } });
        }
      }
      // The gateway routes, under the brand's prefix and under each of its aliases.
      const gateway = remotePolicyRoutePrefixes()
        .filter((prefix) => url.pathname.startsWith(prefix + '/'))
        .map((prefix) => url.pathname.slice(prefix.length))[0];
      if (gateway === '/config')
        return Response.json(
          { origin: config?.origin ?? null },
          { headers: { 'Cache-Control': 'no-store' } },
        );
      if (gateway === '/models') {
        if (!config) return new Response(null, { status: 404 });
        const headers = { 'Cache-Control': 'no-store' };
        try {
          return Response.json({ models: await listModels(config.origin, config.key) }, { headers });
        } catch (error) {
          const problem = error instanceof GatewayError ? error.problem : 'gatewayReply';
          return Response.json({ error: problem }, { status: 502, headers });
        }
      }
      if (url.pathname.startsWith('/models/')) {
        if (!config) return new Response(null, { status: 404 });
        if (request.headers.get('origin') !== 'http://' + host) return new Response(null, { status: 403 });
        try {
          modelRoute(config.origin + url.pathname + url.search);
        } catch {
          return new Response(null, { status: 404 });
        }
        if (
          request.method !== 'GET' ||
          !server.upgrade(request, {
            data: {
              kind: 'remote-policy',
              url: config.origin + url.pathname,
              key: config.key,
              abort: new AbortController(),
            },
          })
        )
          return new Response(null, { status: 426 });
        return;
      }
      if (request.method !== 'GET' && request.method !== 'HEAD') return new Response(null, { status: 405 });
      let name: string;
      try {
        name = decodeURIComponent(new URL(request.url).pathname);
      } catch {
        return new Response(null, { status: 400 });
      }
      const path = resolve(directory, '.' + (name === '/' ? '/index.html' : name));
      if (!path.startsWith(directory + sep) || name.includes('\0'))
        return new Response(null, { status: 404 });
      const file = Bun.file(path);
      if (!(await file.exists())) return new Response(null, { status: 404 });
      const accepted = new Set(
        (request.headers.get('accept-encoding') ?? '')
          .split(',')
          .map((part) => part.trim().toLowerCase())
          .filter((part) => !/;\s*q=0(\.0*)?$/.test(part))
          .map((part) => part.split(';')[0]),
      );
      let body = file,
        encoding: string | undefined;
      for (const [name, suffix] of [
        ['zstd', '.zst'],
        ['gzip', '.gz'],
      ]) {
        const encoded = Bun.file(path + suffix);
        if (!accepted.has(name) || !(await encoded.exists()) || encoded.lastModified !== file.lastModified)
          continue;
        [body, encoding] = [encoded, name];
        break;
      }
      const headers: Record<string, string> = {
        // Package files sit under their content digest and never change. Other files revalidate.
        'Cache-Control': /^\/workcell\/[a-f0-9]{64}\//.test(name)
          ? 'public, max-age=31536000, immutable'
          : 'no-cache',
        'Content-Type': file.type,
        ETag: `"${[file.size.toString(36), file.lastModified.toString(36), encoding].filter(Boolean).join('-')}"`,
        Vary: 'Accept-Encoding',
        // The page streams decoded bytes, so its download progress scales them by the encoded Content-Length.
        'X-Decoded-Length': String(file.size),
        'X-Content-Type-Options': 'nosniff',
      };
      if (encoding) headers['Content-Encoding'] = encoding;
      if (
        request.headers
          .get('if-none-match')
          ?.split(/\s*,\s*/)
          .includes(headers.ETag)
      )
        return new Response(null, { status: 304, headers });
      return new Response(body, { headers });
    },
  });
  boundPort = Number(server.port || port);
  const origStop = server.stop.bind(server);
  server.stop = ((closeActiveConnections?: boolean) => {
    agentHost.closeAll();
    return origStop(closeActiveConnections);
  }) as typeof server.stop;
  return server;
}
if (import.meta.main) {
  await build();
  const vlm = await resolveServerVlmConfig();
  const server = serve(Number(Bun.env.PORT ?? 4316), dist, undefined, undefined, vlm);
  const mcpUrl = `http://127.0.0.1:${server.port}/mcp`;
  console.log(String(server.url));
  console.error(`[mcp] ${mcpUrl}`);
  console.error(`[skill] ${skillUrl(mcpUrl)}`);
  if (vlm) console.error(`[vlm] ${vlm.baseUrl} (${vlm.model})`);
}

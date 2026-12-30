import type { ServerWebSocket } from 'bun';
import { mkdir, rename } from 'node:fs/promises';
import { homedir } from 'node:os';
import { dirname, isAbsolute, join, resolve } from 'node:path';
import { brandLabel, remotePolicyBrand } from '../policy/remote-policy/registry';
import { dial, SocketExchange } from '../policy/remote-policy/transport';
import { maxWireBytes, modelRoute } from '../policy/remote-policy/wire';
import { isObject } from '../sim/contract';

export async function readKey(path: string) {
  const key = (await Bun.file(path).text()).trim();
  if (!key || /[\s\x00-\x1f\x7f]/u.test(key)) throw new Error('Key file must contain one Bearer token');
  return key;
}
export function gatewayOrigin(value: string) {
  const url = new URL(value);
  if (url.protocol !== 'wss:' || (value !== url.origin && value !== url.origin + '/'))
    throw new Error('Expected a trusted WSS origin');
  return url.origin;
}
export interface GatewayConfig {
  origin: string;
  keyFile: string;
}
// The evaluator's gateway and key path, kept outside the checkout in the file the brand names. The key itself stays
// in its own file.
export function configFile() {
  return resolve(Bun.env.XDG_CONFIG_HOME || join(homedir(), '.config'), 'ymir', remotePolicyBrand().configFile);
}
// The gateway the environment states, in the two variables the brand names, or else the saved one.
export async function savedGateway(): Promise<GatewayConfig | undefined> {
  const { envOriginVar, envKeyFileVar } = remotePolicyBrand();
  const origin = Bun.env[envOriginVar],
    keyFile = Bun.env[envKeyFileVar];
  if (origin || keyFile) {
    if (!origin || !keyFile) throw new Error(`Set both ${envOriginVar} and ${envKeyFileVar}, or neither`);
    return { origin: gatewayOrigin(origin), keyFile: resolve(keyFile) };
  }
  const file = Bun.file(configFile());
  if (!(await file.exists())) return;
  const value: unknown = await file.json().catch(() => undefined);
  if (!isObject(value) || typeof value.origin !== 'string' || typeof value.keyFile !== 'string' || !isAbsolute(value.keyFile))
    throw new Error(`Run sim configure again: ${configFile()} is invalid`);
  return { origin: gatewayOrigin(value.origin), keyFile: value.keyFile };
}
export async function saveGateway(config: GatewayConfig) {
  const path = configFile(),
    temp = `${path}.${crypto.randomUUID()}.tmp`;
  await mkdir(dirname(path), { recursive: true, mode: 0o700 });
  await Bun.write(temp, JSON.stringify(config, null, 2) + '\n');
  await rename(temp, path);
  return path;
}
export interface ModelEntry {
  id: string;
  state: string;
}
export type GatewayProblem = 'invalidKey' | 'gatewayUnreachable' | 'gatewayReply';
export class GatewayError extends Error {
  constructor(
    public problem: GatewayProblem,
    message: string
  ) {
    super(message);
  }
}
// Lists the models this key may call, loaded or not. Listing never starts a model.
export async function listModels(origin: string, key: string): Promise<ModelEntry[]> {
  let response: Response;
  try {
    response = await fetch('https://' + new URL(origin).host + '/v1/models', {
      headers: { Authorization: 'Bearer ' + key },
      redirect: 'error',
      signal: AbortSignal.timeout(15_000),
    });
  } catch {
    throw new GatewayError('gatewayUnreachable', 'The model gateway is unreachable');
  }
  if (response.status === 401 || response.status === 403)
    throw new GatewayError('invalidKey', 'The gateway rejected the key; check the local key file');
  if (!response.ok)
    throw new GatewayError('gatewayUnreachable', 'The model list returned HTTP ' + response.status);
  const body: unknown = await response.json().catch(() => undefined);
  const models = isObject(body) ? body.models : undefined;
  if (
    !Array.isArray(models) ||
    models.some((m) => !isObject(m) || typeof m.id !== 'string' || !/^[\w.-]+$/.test(m.id) || typeof m.state !== 'string')
  )
    throw new GatewayError('gatewayReply', 'The gateway returned an unexpected model list');
  return models.map(({ id, state }) => ({ id, state }));
}
function upstream(url: string, key: string, signal: AbortSignal) {
  modelRoute(url);
  // The browser DOM overload shadows Bun's authenticated client in the shared tsconfig.
  const BunSocket = WebSocket as unknown as new (url: string, options: Bun.WebSocketOptions) => WebSocket;
  return dial(
    () =>
      new BunSocket(url, {
        headers: { Authorization: 'Bearer ' + key },
        tls: { rejectUnauthorized: true },
        perMessageDeflate: false,
      }),
    signal,
    true
  );
}
export function direct(url: string, key: string) {
  return async (signal: AbortSignal, lost: (error: Error) => void) =>
    new SocketExchange(await upstream(url, key, signal), lost);
}
export interface RelayConfig {
  origin: string;
  key: string;
}
export interface Peer {
  url: string;
  key: string;
  abort: AbortController;
  remote?: WebSocket;
}
export const relay = {
  data: {} as Peer,
  idleTimeout: 0,
  maxPayloadLength: maxWireBytes,
  backpressureLimit: maxWireBytes,
  closeOnBackpressureLimit: true,
  async open(client: ServerWebSocket<Peer>) {
    try {
      const { url, key, abort } = client.data;
      const remote = await upstream(url, key, abort.signal);
      if (abort.signal.aborted) {
        remote.close();
        return;
      }
      client.data.remote = remote;
      remote.onmessage = ({ data }) => {
        if (!(data instanceof ArrayBuffer) || !data.byteLength || data.byteLength > maxWireBytes)
          client.close(1003, 'Invalid upstream frame');
        else if (client.sendBinary(data) === 0) client.close(1011, 'Relay send failed');
      };
      remote.onerror = () => client.close(1011, `${brandLabel()} connection failed`);
      remote.onclose = ({ code }) => client.close(code === 1000 ? 1000 : 1011, `${brandLabel()} disconnected`);
    } catch (error) {
      if (client.data.abort.signal.aborted) return;
      const message = error instanceof Error ? error.message.slice(0, 100) : `${brandLabel()} handshake failed`;
      // 4401, 4403, 4404 … carry the gateway's handshake refusal to the page.
      const refusal = `${brandLabel()} handshake HTTP `;
      const status = message.startsWith(refusal) ? /^\d{3}$/.exec(message.slice(refusal.length))?.[0] : undefined;
      client.close(status ? 4000 + Number(status) : 1011, message);
    }
  },
  message(client: ServerWebSocket<Peer>, bytes: string | Buffer) {
    const remote = client.data.remote;
    if (typeof bytes === 'string' || !bytes.byteLength)
      return client.close(1003, 'Binary MessagePack required');
    if (remote?.readyState !== WebSocket.OPEN) return client.close(1002, `Wait for ${brandLabel()} metadata`);
    if (remote.bufferedAmount + bytes.byteLength > maxWireBytes)
      return client.close(1013, `${brandLabel()} is backlogged`);
    remote.send(new Uint8Array(bytes));
  },
  close(client: ServerWebSocket<Peer>) {
    client.data.abort.abort();
    client.data.remote?.close();
  },
};

import { brandLabel } from './registry';
import { maxWireBytes, pack, unpack } from './wire';

export async function dial(factory: () => WebSocket, signal: AbortSignal, retry503 = false) {
  const deadline = Date.now() + 180_000;
  while (true) {
    signal.throwIfAborted();
    try {
      return await new Promise<WebSocket>((resolve, reject) => {
        const ws = factory();
        ws.binaryType = 'arraybuffer';
        const finish = () => {
          clearTimeout(timer);
          signal.removeEventListener('abort', abort);
          ws.onopen = ws.onerror = ws.onclose = null;
        };
        const fail = (reason: Error) => {
          finish();
          ws.close();
          reject(reason);
        };
        const abort = () => fail(new Error(`${brandLabel()} connection cancelled`));
        const timer = setTimeout(
          () => fail(new Error(`${brandLabel()} handshake timed out`)),
          Math.min(15_000, deadline - Date.now())
        );
        signal.addEventListener('abort', abort, { once: true });
        ws.onopen = () => {
          finish();
          resolve(ws);
        };
        ws.onerror = (event) => {
          const status = /status code: (\d{3})\b/.exec((event as ErrorEvent).message ?? '')?.[1];
          fail(new Error(status ? `${brandLabel()} handshake HTTP ` + status : `${brandLabel()} connection failed`));
        };
        ws.onclose = () => fail(new Error(`${brandLabel()} closed before metadata`));
      });
    } catch (error) {
      if (
        !retry503 ||
        !(error instanceof Error) ||
        error.message !== `${brandLabel()} handshake HTTP 503` ||
        Date.now() + 5000 >= deadline
      )
        throw error;
      await new Promise<void>((resolve, reject) => {
        const abort = () => {
          clearTimeout(timer);
          reject(new Error(`${brandLabel()} connection cancelled`));
        };
        const timer = setTimeout(() => {
          signal.removeEventListener('abort', abort);
          resolve();
        }, 5000);
        signal.addEventListener('abort', abort, { once: true });
      });
    }
  }
}
export interface Exchange {
  greeting: Promise<Record<string, unknown>>;
  ask(message: Record<string, unknown>, onRoundTrip?: (ms: number) => void): Promise<Record<string, unknown>>;
  close(): void;
}
interface ReceivedFrame {
  message: Record<string, unknown>;
  receivedAt: number;
}
export class SocketExchange implements Exchange {
  private pending?: { resolve(value: ReceivedFrame): void; reject(error: Error): void };
  private fault?: Error;
  readonly greeting;
  constructor(
    private socket: WebSocket,
    onFault: (error: Error) => void
  ) {
    this.greeting = this.receive(200_000).then((frame) => frame.message);
    const fail = (error: Error) => {
      if (this.fault) return;
      this.fault = error;
      this.pending?.reject(error);
      onFault(error);
    };
    socket.onmessage = ({ data }) => {
      const receivedAt = performance.now();
      try {
        if (!this.pending || !(data instanceof ArrayBuffer) || data.byteLength > maxWireBytes)
          throw new Error(`Unexpected ${brandLabel()} WebSocket frame`);
        this.pending.resolve({ message: unpack(new Uint8Array(data)), receivedAt });
      } catch (error) {
        fail(error as Error);
      }
    };
    socket.onclose = (e) =>
      fail(new Error(`${brandLabel()} disconnected (` + e.code + ')' + (e.reason ? ' ' + e.reason : '')));
    socket.onerror = () => fail(new Error(`${brandLabel()} connection failed`));
  }
  private receive(timeout: number): Promise<ReceivedFrame> {
    if (this.fault) return Promise.reject(this.fault);
    if (this.pending) throw new Error(`Concurrent ${brandLabel()} request`);
    return new Promise((resolve, reject) => {
      const clear = () => {
        clearTimeout(timer);
        this.pending = undefined;
      };
      const timer = setTimeout(() => {
        clear();
        this.fault = new Error(`${brandLabel()} reply timed out`);
        reject(this.fault);
      }, timeout);
      this.pending = {
        resolve: (value) => {
          clear();
          resolve(value);
        },
        reject: (error) => {
          clear();
          reject(error);
        },
      };
    });
  }
  async ask(message: Record<string, unknown>, onRoundTrip?: (ms: number) => void) {
    if (this.fault) throw this.fault;
    if (this.socket.readyState !== WebSocket.OPEN) throw new Error(`${brandLabel()} is disconnected`);
    const bytes = pack(message);
    const reply = this.receive(90_000);
    const sentAt = performance.now();
    try {
      this.socket.send(bytes);
    } catch (error) {
      this.pending?.reject(error as Error);
    }
    const frame = await reply;
    onRoundTrip?.(frame.receivedAt - sentAt);
    return frame.message;
  }
  close() {
    this.socket.onclose = this.socket.onerror = this.socket.onmessage = null;
    this.pending?.reject(new Error(`${brandLabel()} connection closed`));
    this.socket.close(1000);
  }
}

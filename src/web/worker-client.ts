import type { Envelope, Reply, Request } from './protocol';

export type RequestWorker = (request: Request) => Promise<Reply>;

interface WorkerHooks {
  onReply: (reply: Reply, unsolicited: boolean) => void;
  onSetupSettled: () => void;
  report: (error: unknown) => void;
}

export function createWorkerClient({ onReply, onSetupSettled, report }: WorkerHooks) {
  let workerError: Error | undefined;
  const worker = new Worker(new URL('./worker.js', location.href), { type: 'module' });
  const pending = new Map<number, { resolve: (value: Reply) => void; reject: (reason: Error) => void }>();
  let nextId = 1;
  const request: RequestWorker = (request) => {
    if (workerError) return Promise.reject(workerError);
    return new Promise((resolve, reject) => {
      const id = nextId++;
      pending.set(id, { resolve, reject });
      try {
        worker.postMessage({ id, request });
      } catch (error) {
        pending.delete(id);
        reject(error);
      }
    });
  };

  worker.onmessage = ({ data: { id, reply } }: MessageEvent<Envelope>) => {
    if (reply.type === 'progress') return onReply(reply, !id);
    const waiter = pending.get(id);
    pending.delete(id);
    if (reply.type === 'error') {
      if (id) waiter?.reject(new Error(reply.message));
      else report(reply.message);
      return;
    }
    // Apply a frame or session before the caller resumes from await request(...).
    try {
      onReply(reply, !id);
      waiter?.resolve(reply);
    } catch (error) {
      if (waiter) waiter.reject(error instanceof Error ? error : new Error(String(error)));
      else report(error);
    }
  };
  worker.onerror = (event) => {
    workerError = new Error(event.message);
    for (const p of pending.values()) p.reject(workerError);
    pending.clear();
    report(workerError);
  };

  // Serialize multi-request setup changes, including validation and cancellation of the prior run.
  let setupChange: Promise<void> | undefined;
  async function changeSetup(action: () => Promise<unknown>) {
    const previous = setupChange;
    const change = (async () => {
      if (previous) await previous.catch(() => {});
      await action();
    })();
    setupChange = change;
    try {
      await change;
    } finally {
      if (setupChange === change) {
        setupChange = undefined;
        onSetupSettled();
      }
    }
  }
  return {
    request,
    changeSetup,
    get setupChange() { return setupChange; },
  };
}

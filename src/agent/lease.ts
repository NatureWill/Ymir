// Who holds control of one simulated robot: nobody, one agent, or the human operator.

export const LEASE_IDLE_MS = 120_000;

export type LeaseTool = 'observe' | 'compile' | 'exec' | 'control' | 'reset' | 'pause' | 'play';

export type RefusalCode =
  'no_workbench' | 'workbench_busy' | 'operator_holds_control' | 'agent_busy' | 'control_lapsed';

export class BackendRefusal extends Error {
  constructor(
    readonly code: RefusalCode,
    readonly detail: string
  ) {
    super(`${code}: ${detail}`);
  }
}

export type Holder = { kind: 'mcp'; id: string; name: string } | { kind: 'pi'; id: 'pi'; name: 'pi' };

export const PI: Holder = { kind: 'pi', id: 'pi', name: 'pi' };

export interface LeaseSnapshot {
  state: 'free' | 'agent' | 'operator';
  holder?: { kind: 'mcp' | 'pi'; name: string };
  calls: number;
}

/** One stretch of control by one holder. A call that ends after it is over counts for nothing. */
interface Tenure {
  holder: Holder;
  calls: number;
  inFlight: number;
  /** Pi's turn is over, so its last call in flight gives control back. */
  turnOver?: boolean;
}

export class Lease {
  private current: Tenure | 'free' | 'operator' = 'free';
  private piRunning = false;
  private idleTimer: ReturnType<typeof setTimeout> | undefined;
  private readonly operator: boolean;
  private readonly idleMs: number;
  private readonly onChange: ((snapshot: LeaseSnapshot) => void) | undefined;
  /** MCP sessions that lost control without giving it back and have not seen the scene since. */
  private readonly lapsed: Set<string>;

  constructor(options: {
    operator: boolean;
    idleMs?: number;
    onChange?: (snapshot: LeaseSnapshot) => void;
    lapsed?: Set<string>;
  }) {
    this.operator = options.operator;
    this.idleMs = options.idleMs ?? LEASE_IDLE_MS;
    this.onChange = options.onChange;
    this.lapsed = options.lapsed ?? new Set();
  }

  snapshot(): LeaseSnapshot {
    if (typeof this.current === 'string') return { state: this.current, calls: 0 };
    const { holder, calls } = this.current;
    return { state: 'agent', holder: { kind: holder.kind, name: holder.name }, calls };
  }

  /** Takes or renews control for one call. `end` must be called when the call is over, `ok` if it succeeded. */
  begin(
    holder: Holder,
    tool: LeaseTool,
    options?: { motion?: boolean }
  ): { took: boolean; end(ok?: boolean): void } {
    if (this.current === 'operator') {
      throw new BackendRefusal('operator_holds_control', 'the operator holds control');
    }
    if (this.current !== 'free' && this.current.holder.id !== holder.id) {
      throw new BackendRefusal('agent_busy', `${this.current.holder.name} holds control`);
    }
    if ((tool === 'exec' || options?.motion) && this.lapsed.has(holder.id)) {
      throw new BackendRefusal(
        'control_lapsed',
        `${holder.name} lost control since its last call; observe before exec`
      );
    }
    const took = this.current === 'free';
    const tenure = this.current === 'free' ? { holder, calls: 0, inFlight: 0 } : this.current;
    this.current = tenure;
    tenure.calls++;
    tenure.inFlight++;
    this.stopIdleTimer();
    this.changed();
    let ended = false;
    return {
      took,
      end: (ok = true) => {
        if (ended) return;
        ended = true;
        tenure.inFlight--;
        if (this.current !== tenure) return;
        if (ok && tool === 'observe') this.lapsed.delete(holder.id);
        if (tenure.turnOver && tenure.inFlight === 0) this.moveTo('free');
        else this.startIdleTimer();
      },
    };
  }

  /** The holder gives control back itself, so it has nothing to catch up on. */
  release(holderId: string): void {
    if (typeof this.current === 'string' || this.current.holder.id !== holderId) return;
    this.moveTo('free');
  }

  sessionEnded(holderId: string): void {
    this.release(holderId);
    this.lapsed.delete(holderId);
  }

  /** Pi's turn holds control from its start to its end, however long Pi thinks. */
  setRunning(running: boolean): void {
    const ended = this.piRunning && !running;
    this.piRunning = running;
    if (typeof this.current === 'string') {
      if (!running) return;
      this.current = { holder: PI, calls: 0, inFlight: 0 };
      this.changed();
    } else if (this.current.holder.kind === 'pi') {
      if (running) {
        this.stopIdleTimer();
        this.current.turnOver = false;
      } else if (ended) {
        if (this.current.inFlight === 0) this.moveTo('free');
        else this.current.turnOver = true;
      }
    }
  }

  operatorRouteRefused(): boolean {
    return typeof this.current !== 'string' && this.current.holder.kind === 'mcp';
  }

  takeOver(): void {
    this.requireOperator();
    if (this.current === 'operator') return;
    this.markLapsed();
    this.moveTo('operator');
  }

  handBack(): void {
    this.requireOperator();
    if (this.current === 'operator') this.moveTo('free');
  }

  holdAgents(): void {
    this.requireOperator();
    if (this.current === 'free') this.moveTo('operator');
  }

  allowAgents(): void {
    this.handBack();
  }

  dispose(): void {
    this.markLapsed();
    this.stopIdleTimer();
    if (this.current !== 'free') this.moveTo('free');
  }

  private requireOperator(): void {
    if (!this.operator) throw new Error('This lease has no operator');
  }

  private tenure(): Tenure | undefined {
    return typeof this.current === 'string' ? undefined : this.current;
  }

  private markLapsed(): void {
    const tenure = this.tenure();
    if (tenure?.holder.kind === 'mcp') this.lapsed.add(tenure.holder.id);
  }

  private moveTo(state: 'free' | 'operator'): void {
    this.stopIdleTimer();
    this.current = state;
    this.changed();
  }

  private startIdleTimer(): void {
    this.stopIdleTimer();
    const tenure = this.tenure();
    if (!tenure || tenure.inFlight > 0 || (tenure.holder.kind === 'pi' && this.piRunning)) return;
    this.idleTimer = setTimeout(() => {
      this.markLapsed();
      this.moveTo('free');
    }, this.idleMs);
  }

  private stopIdleTimer(): void {
    clearTimeout(this.idleTimer);
    this.idleTimer = undefined;
  }

  private changed(): void {
    this.onChange?.(this.snapshot());
  }
}

/** Runs one call under the lease. A refusal from the call that took control gives it straight back. */
export async function withLease<T>(
  lease: Lease,
  holder: Holder,
  tool: LeaseTool,
  run: (took: boolean) => Promise<T>,
  options?: { motion?: boolean }
): Promise<T> {
  const call = lease.begin(holder, tool, options);
  try {
    const result = await run(call.took);
    call.end(true);
    return result;
  } catch (error) {
    if (call.took && error instanceof BackendRefusal) lease.release(holder.id);
    call.end(false);
    throw error;
  }
}

// The Workbench tabs as a backend of the teleop tools: who controls each tab, and which one `/mcp` addresses.
import {
  BackendRefusal,
  Lease,
  withLease,
  type Holder,
  type LeaseSnapshot,
  type LeaseTool,
  type RefusalCode,
} from '../agent/lease';
import type { AgentBackend, AgentStatus } from '../agent/mcp';
import { isObject } from '../sim/contract';

const refusalCodes: readonly RefusalCode[] = [
  'no_workbench',
  'workbench_busy',
  'operator_holds_control',
  'agent_busy',
  'control_lapsed',
];

/** The page behind a bridge. */
export interface WorkbenchPage {
  /** Never throws. */
  send(message: Record<string, unknown>): void;
  call(method: string, params: unknown): Promise<unknown>;
}

/** What the host knows of one stretch of control beyond the lease. */
interface Tenure {
  mcp: boolean;
  calls: number;
  /** From the last receipt of the holder's calls. */
  goalMet: boolean;
  over: boolean;
  /** Whether the page has been told. An MCP session's tenure is announced once the page is taken. */
  announced: boolean;
  /** Settles once the page is the agent's, or has refused to be. Every call of the tenure waits for it. */
  take?: Promise<void>;
}

/** Control of one tab, by MCP sessions, Pi and the operator. */
export class TabControl {
  focusedAt = performance.now();
  private readonly lease: Lease;
  private tenure: Tenure = { mcp: false, calls: 0, goalMet: false, over: true, announced: true };
  private piRunning = false;
  private closed = false;

  constructor(
    private readonly page: WorkbenchPage,
    options: { lapsed: Set<string>; idleMs?: number }
  ) {
    this.lease = new Lease({
      operator: true,
      idleMs: options.idleMs,
      lapsed: options.lapsed,
      onChange: (snapshot) => this.controlChanged(snapshot),
    });
  }

  snapshot(): LeaseSnapshot {
    return this.lease.snapshot();
  }

  /** Runs one tool on the page under the lease. */
  async call(holder: Holder, tool: LeaseTool, params: unknown): Promise<unknown> {
    if (this.closed) throw new Error('Browser bridge disconnected');
    let refused: Tenure | undefined;
    const motion = tool === 'control' && isObject(params) && params.action === 'home';
    const answer = withLease(
      this.lease,
      holder,
      tool,
      async (took) => {
        const tenure = this.tenure;
        if (tenure.mcp) {
          if (took) {
            const take = this.takePage(holder);
            take.catch(() => (refused = tenure));
            tenure.take = take.then(() => this.announce(tenure));
          }
          await this.taken(tenure);
        }
        const result = await this.page.call(tool, params);
        if (isObject(result) && typeof result.goalMet === 'boolean' && result.goalMet !== tenure.goalMet) {
          tenure.goalMet = result.goalMet;
          if (!tenure.over) this.sendControl(this.snapshot());
        }
        return result;
      },
      { motion }
    );
    try {
      return await answer;
    } finally {
      // The page may have locked itself for a take that then timed out. By now the lease is released.
      if (refused) this.announce(refused);
    }
  }

  /** The page's current status. Takes no lease. */
  async status(): Promise<AgentStatus> {
    const live = (await this.page.call('status', {})) as Omit<AgentStatus, 'control'>;
    return { ...live, control: this.snapshot() };
  }

  /** Throws when the commands the operator types in Pi's terminal may not run now. */
  requireOperatorRoute(): void {
    if (!this.lease.operatorRouteRefused()) return;
    throw new BackendRefusal('agent_busy', `${this.snapshot().holder?.name} holds control`);
  }

  /**
   * Pi repeats its state with every report. Only a change counts: a report that is late after a take-over
   * does not take control back from the operator.
   */
  setPiRunning(running: boolean): void {
    if (this.closed || running === this.piRunning) return;
    this.piRunning = running;
    this.lease.setRunning(running);
  }

  /** Handles a message in which the page reports focus or an operator's choice. */
  pageMessage(type: unknown): void {
    if (type === 'focus') this.focusedAt = performance.now();
    else if (type === 'take_control') this.lease.takeOver();
    else if (type === 'hand_back') this.lease.handBack();
    else if (type === 'hold_agents') {
      // The page still shows a tab that is being taken as free, so the hold is meant for the agent taking it.
      if (this.beingTaken()) this.lease.takeOver();
      else this.lease.holdAgents();
    } else if (type === 'allow_agents') this.lease.allowAgents();
  }

  release(holder: Holder): void {
    this.lease.release(holder.id);
  }

  sessionEnded(holder: Holder): void {
    this.lease.sessionEnded(holder.id);
  }

  /** The bridge is gone. A holder that is an MCP session has lapsed. */
  close(): void {
    this.closed = true;
    this.lease.dispose();
  }

  private async takePage({ kind, name }: Holder): Promise<void> {
    try {
      await this.page.call('take', { holder: { kind, name } });
    } catch (error) {
      if (this.closed) throw error;
      const message = error instanceof Error ? error.message : String(error);
      const code = refusalCodes.find((candidate) => message.startsWith(`${candidate}: `));
      throw code
        ? new BackendRefusal(code, message.slice(code.length + 2))
        : new BackendRefusal('workbench_busy', message);
    }
  }

  /** Whether an agent holds control that the page has not been told of. */
  private beingTaken(): boolean {
    return !this.tenure.over && !this.tenure.announced;
  }

  /** The take has settled. The page hears who holds control now, unless that is an agent still taking it. */
  private announce(tenure: Tenure): void {
    tenure.announced = true;
    if (!this.beingTaken()) this.sendControl(this.snapshot());
  }

  private async taken(tenure: Tenure): Promise<void> {
    try {
      await tenure.take;
      // The operator's stop has already run. A call sent now would move the robot after it.
      if (tenure.over) throw this.lostControl();
    } catch (error) {
      // A BackendRefusal makes `withLease` release the holder's lease, which by now may be a later one.
      throw tenure.over && error instanceof BackendRefusal ? new Error(error.message) : error;
    }
  }

  private lostControl(): BackendRefusal {
    return this.snapshot().state === 'operator'
      ? new BackendRefusal('operator_holds_control', 'the operator took control before this call ran')
      : new BackendRefusal('control_lapsed', 'control ended before this call ran; observe before exec');
  }

  private controlChanged(snapshot: LeaseSnapshot): void {
    if (snapshot.state === 'agent') {
      if (this.tenure.over) {
        const mcp = snapshot.holder?.kind === 'mcp';
        this.tenure = { mcp, calls: 0, goalMet: false, over: false, announced: !mcp };
      }
      this.tenure.calls = snapshot.calls;
      if (this.tenure.announced) this.sendControl(snapshot);
      return;
    }
    const { over, announced } = this.tenure;
    const unknown = this.beingTaken();
    this.tenure.over = true;
    // The page hears of it when its take settles.
    if (unknown && snapshot.state === 'free') return;
    this.sendControl(snapshot, !over && announced);
  }

  /** An MCP session reports no status of its own, so the host sends the Agent panel what Pi would. */
  private sendControl(snapshot: LeaseSnapshot, ended = false): void {
    const { mcp, calls, goalMet } = this.tenure;
    this.page.send({ type: 'control_state', ...snapshot, goalMet });
    const running = snapshot.state === 'agent';
    if (!mcp || (!running && !ended)) return;
    const event = { type: 'status', running, toolCalls: calls, goalMet, turns: 0 };
    this.page.send({ type: 'agent_event', event });
  }
}

export function workbenchBackend(
  tabs: () => TabControl[],
  lapsed: Set<string>,
  getPort: () => number
): AgentBackend {
  // An MCP session holds at most one tab. It goes first, since Pi may hold another one.
  const target = (): TabControl => {
    const open = tabs().sort((a, b) => b.focusedAt - a.focusedAt);
    const tab =
      open.find((t) => t.snapshot().holder?.kind === 'mcp') ??
      open.find((t) => t.snapshot().state === 'agent') ??
      open[0];
    if (!tab) throw new BackendRefusal('no_workbench', `Open http://127.0.0.1:${getPort()}/ in a browser`);
    return tab;
  };
  return {
    capabilities: () => ({ reset: true, pause: true }),
    status: async () => target().status(),
    call: async (holder, tool, args) => target().call(holder, tool, args),
    release: (holder) => tabs().forEach((tab) => tab.release(holder)),
    sessionEnded(holder) {
      tabs().forEach((tab) => tab.sessionEnded(holder));
      // Its mark outlives the tab it lapsed on, and there may be no tab now.
      lapsed.delete(holder.id);
    },
  };
}

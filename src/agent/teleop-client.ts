// The teleop operations an agent drives and the content a receipt becomes, shared by the agent hosts.
import type {
  CompileReply,
  CompileRequest,
  ControlRequest,
  DriftPolicy,
  ExecRequest,
  ObserveRequest,
  RuntimeReceipt,
} from '../task/manipulation/runtime';
import type { VlmModelEntry } from '../vlm/config';

export interface TeleopBridgeStatus {
  taskName?: string;
  prompt?: string;
  driftPolicy?: DriftPolicy;
  tableTopM?: number;
  paused?: boolean;
  goalMet?: boolean;
  customInstructions?: string;
  model?: string;
  models?: VlmModelEntry[];
  workspaceDir?: string;
  repoRoot?: string;
}

export interface TeleopClient {
  observe(req: ObserveRequest): Promise<RuntimeReceipt>;
  compile(req: CompileRequest): Promise<CompileReply>;
  exec(req: ExecRequest): Promise<RuntimeReceipt>;
  control(req: ControlRequest): Promise<RuntimeReceipt>;
  status?(): Promise<TeleopBridgeStatus | undefined>;
  action?(path: string, body?: unknown): Promise<unknown>;
  emitEvent?(event: Record<string, unknown>): Promise<void>;
}

export type ToolContent = { type: 'text'; text: string } | { type: 'image'; data: string; mimeType: string };

// The receipt without its frames as JSON text, then a caption and an image for each frame that has pixels.
export function receiptToContent(receipt: RuntimeReceipt): ToolContent[] {
  const { frames, ...summary } = receipt;
  const content: ToolContent[] = [{ type: 'text', text: JSON.stringify(summary) }];
  for (const frame of frames) {
    if (!frame.base64) continue;
    const ev = frame.events.length ? ` events=[${frame.events.join(',')}]` : '';
    const camTag =
      frame.camera === 'left_wrist' || frame.camera === 'right_wrist'
        ? `Wrist (${frame.camera}) close-up`
        : `Frame ${frame.index + 1}/${frames.length} (head)`;
    content.push({
      type: 'text',
      text: `${camTag}: t=${frame.simTimeS.toFixed(2)}s (${frame.relS >= 0 ? 'now' : `${frame.relS.toFixed(2)}s`})${ev}`,
    });
    content.push({
      type: 'image',
      data: frame.base64,
      mimeType: frame.mimeType,
    });
  }
  return content;
}

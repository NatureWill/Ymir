import { describe, expect, test } from 'bun:test';
import { runPiRemotePolicyOrchestrator } from '../src/agent/remote-policy-orchestrator';
import { localManifest, localPhysics } from '../src/host/local';
import { jpegOf } from '../src/host/remote-policy';
import { serve } from '../src/host/serve';
import {
  createOffsetEpisodeHost,
  executeRemotePolicySubtask,
  isStallEligible,
  normalizeVerifierVerdict,
  SimObservationSchedule,
  SimTemporalWindow,
  type OrchestratorSnapshot,
  type VerifierVerdict,
} from '../src/policy/remote-policy/orchestrator';
import { trainingGeometry } from '../src/policy/remote-policy/profile';
import { readTrace } from '../src/policy/remote-policy/recording';
import type { Exchange } from '../src/policy/remote-policy/transport';
import { floats } from '../src/policy/remote-policy/wire';
import { stationPolicy } from '../src/sim/contract';
import { compareRecording, readRecording } from '../src/sim/recording';
import { openEpisode, replayEpisode } from '../src/task/open';
import { resolveTask, seedsOf } from '../src/task/task';
import { applyServiceTierToPayload, resolveWireServiceTier } from '../src/vlm/config';
import { resolve } from 'node:path';

const TINY_JPEG =
  '/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAP//////////////////////////////////////////////////////////////////////////////////////wgALCAABAAEBAREA/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPxA=';

describe('Natura-1 orchestrator temporal window, stall deferral, and service tier mapping', () => {
  test('maps fast service tier to priority when model advertises priority', () => {
    expect(resolveWireServiceTier('fast', ['priority'])).toBe('priority');
    expect(resolveWireServiceTier('fast', ['fast', 'priority'])).toBe('fast');
    expect(resolveWireServiceTier('fast', undefined)).toBe('fast');
    expect(resolveWireServiceTier('priority', ['priority'])).toBe('priority');
    expect(resolveWireServiceTier('auto', ['priority'])).toBeUndefined();

    const payload = applyServiceTierToPayload({ model: 'codex/gpt-5.4' }, 'fast', ['priority']);
    expect(payload).toEqual({ model: 'codex/gpt-5.4', service_tier: 'priority' });
  });

  test('SimObservationSchedule promotes to extended on suspected_stall or every 3rd check', () => {
    const sched = new SimObservationSchedule();
    expect(sched.mode).toBe('normal');
    expect(sched.observe('in_progress')).toBe('normal');
    expect(sched.observe('in_progress')).toBe('extended');
    expect(sched.observe('in_progress')).toBe('normal');
    expect(sched.observe('suspected_stall')).toBe('extended');
  });

  test('SimTemporalWindow selects deduplicated chronological offsets and defers premature stalled verdicts', () => {
    const win = new SimTemporalWindow(10.0);
    for (let s = 0; s <= 14; s += 1) {
      win.observe(10.0 + s, `data:image/jpeg;base64,${TINY_JPEG}`);
    }
    const normal = win.select('normal');
    expect(normal[0].secondsSinceInstruction).toBe(0);
    expect(normal[normal.length - 1].secondsSinceInstruction).toBe(14);
    for (let i = 1; i < normal.length; i++) {
      expect(normal[i].secondsSinceInstruction).toBeGreaterThan(normal[i - 1].secondsSinceInstruction);
    }

    // Normal mode is never stall-eligible even over 14s
    expect(
      isStallEligible(
        'normal',
        normal.map((f) => f.secondsSinceInstruction)
      )
    ).toBe(false);
    const deferred = normalizeVerifierVerdict(
      { status: 'stalled', evidence: 'Hovering without progress', confidence: 0.9 },
      'normal',
      normal.map((f) => f.secondsSinceInstruction),
      120
    );
    expect(deferred.status).toBe('suspected_stall');
    expect(deferred.reportedStatus).toBe('stalled');
    expect(deferred.stallDeferred).toBe(true);

    // Extended mode with >= 4 frames and >= 12s span accepts stalled
    const extended = win.select('extended');
    expect(
      isStallEligible(
        'extended',
        extended.map((f) => f.secondsSinceInstruction)
      )
    ).toBe(true);
    const accepted = normalizeVerifierVerdict(
      { status: 'stalled', evidence: 'Hovering for 14s', confidence: 0.9 },
      'extended',
      extended.map((f) => f.secondsSinceInstruction),
      150
    );
    expect(accepted.status).toBe('stalled');
    expect(accepted.stallDeferred).toBe(false);
  });
});

describe('Continuous multi-subtask Episode splicing and Pi orchestrator execution', () => {
  test('two sequential Natura-1 subtasks splice into one Episode via createOffsetEpisodeHost and replay bit-for-bit', async () => {
    const spec = await localManifest('nominal');
    const rawTask = await Bun.file(resolve('examples/stack-three.json')).json();
    const task = resolveTask(rawTask, spec);
    const seed = seedsOf(task)[0];
    const geometry = await trainingGeometry(
      await Bun.file(resolve('artifacts/workcell/training-geometry.json')).bytes()
    );
    const world = await localPhysics(spec);
    try {
      const ep = openEpisode(world, task, seed, {
        horizonTicks: 3600,
        policy: stationPolicy(spec),
        capture: true,
      });

      const tcanvasJpeg = await jpegOf({
        camera: 'head_rgb',
        width: 448,
        height: 384,
        pixels: new Uint8Array(448 * 384 * 3).fill(180),
      });
      const tcanvasMeta = {
        type: 'metadata',
        protocol: 10,
        first_block_anchor: 'initial_state',
        frame_width: 448,
        frame_height: 384,
        frame_encoding: 'jpeg',
        views: 1,
        frames_per_chunk: 4,
        action_shape: [8, 81],
        classifier_free_guidance: false,
        block_state: true,
      };
      const zeroAction = floats(new Array(8 * 81).fill(0), [8, 81]);
      let nextSessionId = 100n;
      const makeMockExchange = (): Exchange => {
        const sid = nextSessionId++;
        return {
          greeting: Promise.resolve(tcanvasMeta),
          async ask(msg: Record<string, unknown>, onRoundTrip?: (ms: number) => void) {
            onRoundTrip?.(12);
            if (msg.type === 'end_session') {
              return { type: 'session_ended', session_id: msg.session_id ?? sid };
            }
            return {
              type: 'action',
              session_id: sid,
              step_id: msg.step_id,
              action: zeroAction,
            };
          },
          close() {},
        } as unknown as Exchange;
      };

      const outerHost = {
        async advance(ticks: number) {
          ep.advance(ticks);
          return ep.sample();
        },
        async append(commands: Parameters<typeof ep.append>[0], until: number) {
          ep.append(commands, until);
        },
        async expose() {
          return {
            tick: ep.tick,
            jpeg: tcanvasJpeg,
            camera: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
          };
        },
      };

      // Subtask 1 stops when background Verifier reports `succeeded`
      let verifyCalls1 = 0;
      const out1 = await executeRemotePolicySubtask({
        host: outerHost,
        spec,
        geometry,
        seed,
        policyModel: 'mock-tcanvas',
        horizonTicks: 3600,
        confirmedUntilTick: 0,
        connect: async () => makeMockExchange(),
        policyMode: 'sync',
        instruction: 'Push the block halfway.',
        maxSimS: 10,
        verifyIntervalSimS: 0.8,
        getState: () => ({
          tick: ep.tick,
          joints: ep.sample().joints,
          done: ep.done,
          goalSuccess: ep.result().success,
        }),
        captureHeadJpeg: () => TINY_JPEG,
        verify: async ({ observationMode, frames }): Promise<VerifierVerdict> => {
          verifyCalls1++;
          return normalizeVerifierVerdict(
            {
              status: 'succeeded',
              evidence: 'Block reached midpoint',
              confidence: 0.92,
            },
            observationMode,
            frames.map((f) => f.secondsSinceInstruction),
            10
          );
        },
      });

      expect(out1.stopReason).toBe('succeeded');
      expect(verifyCalls1).toBe(1);
      expect(ep.tick).toBe(out1.confirmedUntilTick);
      expect(ep.tick).toBeGreaterThanOrEqual(480);

      // Subtask 2 continues seamlessly from `out1.confirmedUntilTick` in Dual-Phase Async mode!
      const out2 = await executeRemotePolicySubtask({
        host: outerHost,
        spec,
        geometry,
        seed,
        policyModel: 'mock-tcanvas',
        horizonTicks: 3600,
        confirmedUntilTick: out1.confirmedUntilTick,
        connect: async () => makeMockExchange(),
        policyMode: 'async',
        instruction: 'Push the block onto the goal marker.',
        maxSimS: 10,
        verifyIntervalSimS: 0.8,
        getState: () => ({
          tick: ep.tick,
          joints: ep.sample().joints,
          done: ep.done,
          goalSuccess: ep.result().success,
        }),
        captureHeadJpeg: () => TINY_JPEG,
        verify: async ({ observationMode, frames }): Promise<VerifierVerdict> =>
          normalizeVerifierVerdict(
            { status: 'succeeded', evidence: 'Block is on target', confidence: 0.95 },
            observationMode,
            frames.map((f) => f.secondsSinceInstruction),
            12
          ),
      });

      expect(out2.stopReason).toBe('succeeded');
      expect(out2.asyncActive).toBe(true);
      expect(out2.startTick).toBe(out1.endTick);
      expect(ep.tick).toBe(out2.confirmedUntilTick);
      expect(ep.tick).toBeGreaterThan(out1.endTick);

      // Snapshot `asActions` replays the spliced two-subtask trajectory bit-for-bit
      const snap = ep.snapshot(undefined, true);
      expect(snap.policy.id).toBe('actions');
      expect(snap.spec.horizonTicks).toBe(ep.tick);
      const parsed = readRecording(JSON.parse(JSON.stringify(snap)), spec, readTrace);
      const replayed = replayEpisode(world, parsed);
      replayed.advance(parsed.spec.horizonTicks);
      expect(compareRecording(parsed, replayed.recording()).matches).toBe(true);
    } finally {
      world.close();
    }
  });

  test('runPiRemotePolicyOrchestrator drives multi-turn Pi AgentSession with tool calls, KV cache metrics, and priority tier', async () => {
    const receivedPayloads: Record<string, unknown>[] = [];
    let plannerTurn = 0;

    const mockVlm = Bun.serve({
      port: 0,
      hostname: '127.0.0.1',
      async fetch(req) {
        const url = new URL(req.url);
        if (url.pathname.endsWith('/chat/completions')) {
          const body = (await req.json()) as Record<string, unknown>;
          receivedPayloads.push(body);
          const tools = (body.tools as { function?: { name?: string } }[] | undefined) ?? [];
          const isVerifier = tools.some((t) => t.function?.name === 'submit_verdict');

          let toolName: string;
          let toolArgs: Record<string, unknown>;
          if (isVerifier) {
            toolName = 'submit_verdict';
            toolArgs = {
              status: 'succeeded',
              evidence: 'Target object placed and released.',
              confidence: 0.94,
              reason: 'Subtask complete',
            };
          } else {
            plannerTurn++;
            if (plannerTurn === 1) {
              toolName = 'run_policy_subtask';
              toolArgs = {
                reason: 'First place the pear in the bowl.',
                instruction: 'Pick up the yellow pear and place it in the red bowl, then release it.',
                expected_outcome: 'Yellow pear rests inside red bowl.',
              };
            } else if (plannerTurn === 2) {
              toolName = 'run_policy_subtask';
              toolArgs = {
                reason: 'Pear is in bowl; now press the soap pump.',
                instruction: 'Press down on the black pump head of the soap bottle.',
                expected_outcome: 'Soap pump pressed down.',
              };
            } else {
              toolName = 'complete_task';
              toolArgs = {
                reason: 'Both the pear placement and soap pump press are complete.',
              };
            }
          }

          const chunks = [
            {
              choices: [
                {
                  index: 0,
                  delta: {
                    role: 'assistant',
                    tool_calls: [
                      {
                        index: 0,
                        id: `call_${receivedPayloads.length}`,
                        type: 'function',
                        function: { name: toolName, arguments: JSON.stringify(toolArgs) },
                      },
                    ],
                  },
                  finish_reason: null,
                },
              ],
            },
            {
              choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }],
              usage: {
                prompt_tokens: 1200,
                completion_tokens: 80,
                total_tokens: 1280,
                prompt_tokens_details: { cached_tokens: 900 },
              },
            },
          ];

          return new Response(
            chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join('') + 'data: [DONE]\n\n',
            {
              status: 200,
              headers: { 'Content-Type': 'text/event-stream' },
            }
          );
        }
        return new Response(null, { status: 404 });
      },
    });

    try {
      let simTick = 0;
      const executedInstructions: string[] = [];
      const snapshots: OrchestratorSnapshot[] = [];

      const report = await runPiRemotePolicyOrchestrator({
        baseUrl: `http://127.0.0.1:${mockVlm.port}/v1`,
        modelId: 'codex/gpt-5.4',
        apiKey: 'sk-test-key',
        modelEntry: {
          id: 'codex/gpt-5.4',
          reasoning: true,
          reasoningLevels: ['low', 'medium', 'high', 'xhigh'],
          serviceTiers: ['priority'],
        },
        reasoning: 'high',
        serviceTier: 'fast',
        verifyIntervalSimS: 4,
        maxSubtaskSimS: 16,
        maxSubtasks: 6,
        onSnapshot: (s) => snapshots.push(s),
        env: {
          originalTask: 'First place the pear in the bowl, then press the soap pump.',
          taskName: 'cx-pack-pear-then-soap-pump',
          seed: 42,
          physicsHz: 600,
          horizonTicks: 36000,
          sceneObjects: [{ name: 'pear' }, { name: 'red_bowl', isContainer: true }, { name: 'soap_bottle' }],
          getState: async () => ({ tick: simTick, done: false, goalSuccess: false }),
          captureHeadJpeg: async () => TINY_JPEG,
          executeSubtask: async (sub) => {
            executedInstructions.push(sub.instruction);
            const startTick = simTick;
            simTick += 2400;
            const verdict = await sub.verify({
              observationMode: 'normal',
              frames: [
                { secondsSinceInstruction: 0, jpegBase64: TINY_JPEG },
                { secondsSinceInstruction: 4, jpegBase64: TINY_JPEG },
              ],
            });
            return {
              stopReason: verdict.status,
              startTick,
              endTick: simTick,
              confirmedUntilTick: simTick,
              simDurationS: 4,
              actionBlocks: 5,
              sentFrames: 5,
              requestMs: [180, 190],
              asyncActive: false,
              cleanup: 'ok',
              goalSuccess: false,
              verifierStatus: verdict.status,
              verifierEvidence: verdict.evidence,
              verifierReason: verdict.reason,
              verifierConfidence: verdict.confidence,
              verifierChecks: 1,
              settledHeadJpeg: TINY_JPEG,
              keyframes: [{ label: 'subtask_end', simTimeS: 4, jpegBase64: TINY_JPEG }],
            };
          },
        },
      });

      expect(report.snapshot.phase).toBe('completed');
      expect(report.subtasks).toBe(2);
      expect(report.verifierCalls).toBe(2);
      expect(executedInstructions[0]).toContain('yellow pear');
      expect(executedInstructions[1]).toContain('pump');
      // Exact 5 VLM turns (3 planner + 2 verifier) — no redundant post-verdict or post-complete turns!
      expect(receivedPayloads.length).toBe(5);
      for (const p of receivedPayloads) {
        expect(p.reasoning_effort).toBe('high');
        expect(p.service_tier).toBe('priority');
      }
      expect(report.usage.cacheRead).toBeGreaterThan(0);
      expect(report.usage.cacheHitRate).toBeGreaterThan(0);
      expect(snapshots.some((s) => s.phase === 'verifying')).toBe(true);
      expect(snapshots.at(-1)?.phase).toBe('completed');
    } finally {
      mockVlm.stop(true);
    }
  });

  test('serve() /agent/natura-1-orchestrate enforces origin check and runs bidirectional WebSocket orchestration', async () => {
    let turn = 0;
    const mockVlm = Bun.serve({
      port: 0,
      hostname: '127.0.0.1',
      async fetch(req) {
        const url = new URL(req.url);
        if (url.pathname.endsWith('/models')) {
          return Response.json({
            data: [
              {
                id: 'codex/gpt-5.4',
                reasoning: true,
                reasoning_levels: ['low', 'medium', 'high'],
                service_tiers: [{ id: 'priority', name: 'Fast' }],
              },
            ],
          });
        }
        if (url.pathname.endsWith('/chat/completions')) {
          const body = (await req.json()) as { tools?: { function?: { name?: string } }[] };
          const isVerifier = (body.tools ?? []).some((t) => t.function?.name === 'submit_verdict');
          const toolName = isVerifier
            ? 'submit_verdict'
            : ++turn === 1
              ? 'run_policy_subtask'
              : 'complete_task';
          const toolArgs = isVerifier
            ? { status: 'succeeded', evidence: 'Button pressed', confidence: 0.9, reason: 'Done' }
            : turn === 1
              ? {
                  reason: 'Press red button',
                  instruction: 'Press the red button on top of the control box.',
                  expected_outcome: 'Red button pressed.',
                }
              : { reason: 'All controls operated.' };
          const chunks = [
            {
              choices: [
                {
                  index: 0,
                  delta: {
                    role: 'assistant',
                    tool_calls: [
                      {
                        index: 0,
                        id: `ws_call_${Date.now()}`,
                        type: 'function',
                        function: { name: toolName, arguments: JSON.stringify(toolArgs) },
                      },
                    ],
                  },
                  finish_reason: null,
                },
              ],
            },
            { choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }] },
          ];
          return new Response(
            chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join('') + 'data: [DONE]\n\n',
            { status: 200, headers: { 'Content-Type': 'text/event-stream' } }
          );
        }
        return new Response(null, { status: 404 });
      },
    });

    const hostServer = serve(0, undefined, undefined, undefined, {
      baseUrl: `http://127.0.0.1:${mockVlm.port}/v1`,
      model: 'codex/gpt-5.4',
      apiKey: 'sk-test-key',
      reasoning: 'high',
      serviceTier: 'fast',
    });

    try {
      const origin = `http://127.0.0.1:${hostServer.port}`;
      const crossRes = await fetch(`${origin}/agent/natura-1-orchestrate`, {
        headers: { Origin: 'https://evil.example' },
      });
      expect(crossRes.status).toBe(403);

      const snapshots: OrchestratorSnapshot[] = [];
      let tick = 0;
      const doneReport = await new Promise<{ snapshot: OrchestratorSnapshot }>((resolveDone, rejectDone) => {
        const ws = new WebSocket(`ws://127.0.0.1:${hostServer.port}/agent/natura-1-orchestrate`, {
          headers: { Origin: origin },
        } as unknown as string[]);

        ws.addEventListener('open', () => {
          ws.send(
            JSON.stringify({
              type: 'start',
              originalTask: 'Press the red button.',
              taskName: 'button-test',
              seed: 1,
              physicsHz: 600,
              horizonTicks: 18000,
              sceneObjects: [{ name: 'control_box' }],
            })
          );
        });

        ws.addEventListener('message', (ev) => {
          const msg = JSON.parse(String(ev.data)) as Record<string, unknown>;
          if (msg.type === 'snapshot') {
            snapshots.push(msg.snapshot as OrchestratorSnapshot);
            return;
          }
          if (msg.type === 'rpc_req') {
            const id = String(msg.id);
            if (msg.method === 'get_state') {
              ws.send(
                JSON.stringify({
                  type: 'rpc_res',
                  id,
                  ok: true,
                  result: { tick, done: false, goalSuccess: false },
                })
              );
            } else if (msg.method === 'capture_head') {
              ws.send(JSON.stringify({ type: 'rpc_res', id, ok: true, result: { jpeg: TINY_JPEG } }));
            } else if (msg.method === 'execute_subtask') {
              const vId = 'v1';
              const onVerify = (vev: MessageEvent) => {
                const vmsg = JSON.parse(String(vev.data)) as Record<string, unknown>;
                if (vmsg.type === 'verify_res' && vmsg.id === vId) {
                  ws.removeEventListener('message', onVerify);
                  tick += 2400;
                  ws.send(
                    JSON.stringify({
                      type: 'rpc_res',
                      id,
                      ok: true,
                      result: {
                        stopReason: 'succeeded',
                        startTick: 0,
                        endTick: tick,
                        confirmedUntilTick: tick,
                        simDurationS: 4,
                        actionBlocks: 5,
                        sentFrames: 5,
                        requestMs: [120],
                        asyncActive: false,
                        cleanup: 'ok',
                        goalSuccess: false,
                        verifierStatus: 'succeeded',
                        verifierEvidence: 'Button pressed',
                        verifierReason: 'Done',
                        verifierChecks: 1,
                        settledHeadJpeg: TINY_JPEG,
                        keyframes: [],
                      },
                    })
                  );
                }
              };
              ws.addEventListener('message', onVerify);
              ws.send(
                JSON.stringify({
                  type: 'verify_req',
                  id: vId,
                  observationMode: 'normal',
                  frames: [
                    { secondsSinceInstruction: 0, jpegBase64: TINY_JPEG },
                    { secondsSinceInstruction: 4, jpegBase64: TINY_JPEG },
                  ],
                })
              );
            }
          } else if (msg.type === 'done') {
            ws.close();
            resolveDone(msg.report as { snapshot: OrchestratorSnapshot });
          } else if (msg.type === 'error') {
            ws.close();
            rejectDone(new Error(String(msg.error)));
          }
        });
      });

      expect(doneReport.snapshot.phase).toBe('completed');
      expect(doneReport.snapshot.timeline.length).toBe(1);
      expect(snapshots.some((s) => s.phase === 'running')).toBe(true);
    } finally {
      hostServer.stop(true);
      mockVlm.stop(true);
    }
  });
});

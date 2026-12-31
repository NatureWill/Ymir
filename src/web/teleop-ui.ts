import type { ManipulationIR } from '../ir/schema';
import type { Vec3 } from '../sim/contract';
import { tableOf } from '../sim/scene';
import type { ManipulationIntent, MotionFrame, SpeedProfile, TeleopSide, TeleopTargetSide } from '../task/teleop';
import { operatorBlocked, operatorMay } from './control-lock';
import { el, type Bind } from './dom';
import type { Key } from './locale';
import type { CompiledPreviewReply, Frame, LiveStreamCommand, Session, WorkspaceMode } from './protocol';
import type { GizmoHit, OverlayDensity } from './teleop-overlay';
import { TeleopRemote } from './teleop-remote';
import type { CameraPreset, ViewMode, WorkcellView } from './view';
import type { RequestWorker } from './worker-client';

interface TeleopHost {
  readonly workspace: WorkspaceMode;
  readonly current: Frame;
  readonly view: WorkcellView;
  readonly mode: ViewMode;
  readonly session: Session;
  readonly playing: boolean;
  readonly builderActive: boolean;
  bind: Bind;
  t: (key: Key) => string;
  report: (error: unknown) => void;
  request: RequestWorker;
  setMode: (mode: ViewMode) => void;
  showFrame: (frame: Frame) => void;
  pin: (index?: number) => void;
}

export function createTeleopUI(host: TeleopHost) {
  const { bind, t, report, request, setMode, showFrame } = host;
  let teleopSide: TeleopTargetSide = 'left';
  let teleopHoverM = 0.06;
  let teleopMotion: 'arc' | 'direct' = 'arc';
  let teleopProfile: SpeedProfile = 'normal';
  let teleopFrame: MotionFrame = 'table';
  let teleopContactStop = false;
  let teleopSlipStop = true;
  let teleopReleaseLift = false;
  let teleopPourPivot = false;
  let teleopHudGrid = false;
  let teleopGizmoDensity: OverlayDensity = (() => {
    const saved = localStorage.getItem('ymir-teleop-gizmo');
    return saved === 'off' || saved === 'minimal' || saved === 'full' ? saved : 'minimal';
  })();
  let teleopPosStep = 0.015;
  let teleopAngStep = 15;
  let teleopCamera: CameraPreset | 'head' = 'iso';
  let teleopUserPaused = false;
  let teleopDrag:
    | {
        side: TeleopSide | 'coop';
        kind: GizmoHit['kind'];
        anchor: Vec3;
        startHit?: Vec3;
        startX: number;
        startY: number;
        lastSent: number;
      }
    | undefined;
  let teleopHoverGizmo: GizmoHit | undefined;

  const handRemote = new TeleopRemote({
    t,
    report,
    options: () => ({
      profile: teleopProfile,
      frame: teleopFrame,
      contact: teleopContactStop,
      slip: teleopSlipStop,
      releaseLift: teleopReleaseLift,
    }),
    compile: (ir) => compileTeleopIR(ir),
    // A field also sends its value as it loses focus, which the lock makes it do.
    exec: async (ir) => {
      if (operatorBlocked()) return host.current;
      teleopUserPaused = false;
      return execTeleopIR(ir, undefined, true);
    },
    streamLive: (cmd) => {
      if (!operatorBlocked()) streamTeleopLive(cmd);
    },
    setApproach: (approach) => {
      if (operatorBlocked()) return;
      void sendTeleop({ type: 'orient', side: teleopSide, approach, profile: teleopProfile, stopOnSlip: teleopSlipStop }).catch(report);
    },
  });

  function placeTeleopTags() {
    const teleop = host.workspace === 'teleop' ? host.current?.teleop : undefined;
    const canvas = el('canvas');
    const hud = el('head-hud');
    const showHud = Boolean(teleop && host.mode === 'head' && teleopHudGrid);
    hud.toggleAttribute('hidden', !showHud);
    if (showHud) {
      hud.style.left = canvas.offsetLeft + 'px';
      hud.style.top = canvas.offsetTop + 'px';
      hud.style.width = canvas.clientWidth + 'px';
      hud.style.height = canvas.clientHeight + 'px';
    }
    for (const side of ['left', 'right'] as const) {
      const tag = el(`teleop-tag-${side}`);
      const hand = teleop?.[side];
      const at = hand && teleopGizmoDensity !== 'off' ? host.view.projectPoint(hand.target) : undefined;
      tag.hidden = !at;
      if (!at || !hand) continue;
      tag.style.left = canvas.offsetLeft + at.x + 'px';
      tag.style.top = canvas.offsetTop + at.y + 'px';
      tag.dataset.reachable = String(hand.reachable);
      tag.dataset.contact = String(hand.contact);
      tag.dataset.held = String(hand.held);
    }
  }

  let compileVersion = 0;
  async function compileTeleopIR(program?: ManipulationIR, camera?: number[]): Promise<CompiledPreviewReply | undefined> {
    const version = ++compileVersion;
    const label = el('remote-preview');
    if (!program) {
      label.hidden = true;
      host.view?.previewHand();
      return undefined;
    }
    const reply = await request({ type: 'compileIR', program, camera });
    if (version !== compileVersion || host.workspace !== 'teleop' || reply.type !== 'compiled') return undefined;
    const side: TeleopSide = teleopSide === 'right' ? 'right' : 'left';
    const hand = reply.result.previewHands[side] ?? Object.values(reply.result.previewHands)[0];
    if (hand) {
      host.view.previewHand({ ...hand, poses: reply.result.poses });
      label.hidden = false;
      label.dataset.side = hand.side;
      el('remote-clipped').hidden = !hand.limited.length && reply.result.ok;
    } else {
      label.hidden = true;
      host.view.previewHand();
    }
    return reply.result;
  }

  async function execTeleopIR(
    program: ManipulationIR,
    camera?: number[],
    autoPlay = true,
    admit?: () => void
  ): Promise<Frame> {
    if (autoPlay && !host.playing && !teleopUserPaused) await request({ type: 'play' });
    admit?.();
    const reply = await request({ type: 'execIR', program, camera });
    if (reply.type !== 'frame') throw new Error('Unexpected worker reply');
    showFrame(reply.frame);
    return reply.frame;
  }

  function streamTeleopLive(command: LiveStreamCommand) {
    if (!host.playing && !teleopUserPaused) void request({ type: 'play' });
    void request({ type: 'streamLive', command })
      .then((reply) => {
        if (reply.type === 'frame') showFrame(reply.frame);
      })
      .catch(report);
  }

  function previewDraft() {
    void compileTeleopIR(undefined);
  }

  function updateTeleopUI(frame: Frame) {
    const teleop = host.workspace === 'teleop' ? frame.teleop : undefined;
    host.view.setTeleop(teleop, teleopSide);
    if (!teleop) return;
    const tableTop = tableOf(host.session.task.scene).tableTopM;
    for (const btn of el('teleop-active-side').querySelectorAll<HTMLButtonElement>('button'))
      btn.setAttribute('aria-pressed', String(btn.dataset.select === teleopSide));
    for (const btn of el('teleop-camera-bar').querySelectorAll<HTMLButtonElement>('button'))
      btn.setAttribute('aria-pressed', String(btn.dataset.cam === teleopCamera));
    const ref = teleop[teleopSide === 'right' ? 'right' : 'left'];
    for (const btn of el('teleop-approach-bar').querySelectorAll<HTMLButtonElement>('button'))
      btn.setAttribute('aria-pressed', String(btn.dataset.approach === ref.approach));
    handRemote.update(frame, teleopSide, tableTop);
    const hasGoal = !!host.session.goal;
    el('teleop-goal-row').hidden = !hasGoal;
    if (hasGoal) {
      const met = frame.result.success === true;
      const badge = el('teleop-goal-status');
      badge.dataset.met = String(met);
      badge.textContent = t(met ? 'teleopGoalMet' : 'teleopGoalPending');
    }
    el<HTMLButtonElement>('teleop-export').disabled = frame.sample.tick < 1;
  }

  async function sendTeleop(action: ManipulationIntent, autoPlay = true, scheduled = false) {
    const manual = host.workspace === 'teleop' && !scheduled;
    const stop = action.type === 'stop';
    if (manual && stop) handRemote.stop();
    const state = host.current.teleop;
    const inFlight = [state?.latest, state?.left.operation, state?.right.operation].some(op =>
      op && op.phase !== 'finished' && op.phase !== 'rejected');
    // A paused direct jog has no next physics tick at which to admit a queued stop.
    const jog = manual && (!stop || (!host.current.playing && !inFlight));
    const reply = await request({ type: 'teleop', action, jog });
    if (reply.type !== 'frame') throw new Error('Missing teleop frame');
    if (autoPlay && (host.workspace === 'teleop' || host.workspace === 'agent') && !host.current.playing && !teleopUserPaused) {
      await request({ type: 'play' });
    }
    return host.current;
  }
  function resolveClickSide(point: Vec3): TeleopSide {
    if (teleopSide === 'left' || teleopSide === 'right') return teleopSide;
    const teleop = host.current?.teleop;
    if (!teleop) return point[1] >= 0 ? 'left' : 'right';
    const dl = Math.hypot(point[0] - teleop.left.actual[0], point[1] - teleop.left.actual[1]);
    const dr = Math.hypot(point[0] - teleop.right.actual[0], point[1] - teleop.right.actual[1]);
    return dl <= dr ? 'left' : 'right';
  }
  function setTeleopSide(next: TeleopTargetSide) {
    teleopSide = next;
    if (host.current) updateTeleopUI(host.current);
  }

  function keydown(e: KeyboardEvent, editing: boolean) {
    if (!operatorMay('teleop-panel')) return;
    if (host.workspace !== 'teleop' || !host.current?.teleop || e.metaKey || e.ctrlKey || e.altKey || editing)
      return;
    const fine = e.shiftKey;
    const stepM = fine ? Math.max(0.005, teleopPosStep / 3) : teleopPosStep;
    const stepDeg = fine ? Math.max(5, Math.round(teleopAngStep / 3)) : teleopAngStep;
    const k = e.key.toLowerCase();
    if (k === '1') return setTeleopSide('left');
    if (k === '2') return setTeleopSide('right');
    if (k === '3') return setTeleopSide('both');
    if (e.key === 'Tab' && (e.target === document.body || e.target === el('canvas'))) {
      e.preventDefault();
      setTeleopSide(teleopSide === 'left' ? 'right' : 'left');
      return;
    }
    if (handRemote.key(k, fine)) {
      e.preventDefault();
      return;
    }
    if (e.code === 'Space' && !(e.target instanceof HTMLButtonElement)) {
      e.preventDefault();
      const ref = host.current.teleop[teleopSide === 'right' ? 'right' : 'left'];
      const next = ref.closure >= 0.5 ? 0 : 1;
      sendTeleop({
        type: 'grip',
        side: teleopSide,
        closure: next,
        ...(next === 0 && teleopReleaseLift && { retractM: 0.04 }),
      }).catch(report);
      return;
    }
    const moveMap: Record<string, Vec3> = {
      w: [stepM, 0, 0],
      s: [-stepM, 0, 0],
      a: [0, stepM, 0],
      d: [0, -stepM, 0],
      q: [0, 0, stepM],
      e: [0, 0, -stepM],
    };
    const moveOpts = () => ({
      profile: fine ? ('creep' as const) : teleopProfile,
      until: teleopContactStop ? ('contact' as const) : ('reached' as const),
      stopOnSlip: teleopSlipStop,
    });
    if (moveMap[k]) {
      e.preventDefault();
      sendTeleop({
        type: 'nudge',
        side: teleopSide,
        deltaM: moveMap[k],
        frame: teleopFrame,
        ...moveOpts(),
      }).catch(report);
      return;
    }
    const pivot = teleopPourPivot ? { pivotOffsetM: 0.045 } : {};
    if (k === 'r' || k === 'f') {
      e.preventDefault();
      sendTeleop({
        type: 'nudge',
        side: teleopSide,
        deltaYawDeg: k === 'r' ? stepDeg : -stepDeg,
        ...pivot,
        ...moveOpts(),
      }).catch(report);
      return;
    }
    if (k === 't' || k === 'g') {
      e.preventDefault();
      sendTeleop({
        type: 'nudge',
        side: teleopSide,
        deltaPitchDeg: k === 't' ? stepDeg : -stepDeg,
        ...pivot,
        ...moveOpts(),
      }).catch(report);
      return;
    }
    if (k === 'z' || k === 'c') {
      e.preventDefault();
      sendTeleop({
        type: 'nudge',
        side: teleopSide,
        deltaRollDeg: k === 'c' ? stepDeg : -stepDeg,
        ...pivot,
        ...moveOpts(),
      }).catch(report);
      return;
    }
    if (k === 'x') {
      e.preventDefault();
      sendTeleop({
        type: 'orient',
        side: teleopSide,
        yawDeg: 0,
        pitchDeg: 0,
        rollDeg: 0,
        profile: teleopProfile,
        stopOnSlip: teleopSlipStop,
      }).catch(report);
      return;
    }
    if (k === 'h') {
      e.preventDefault();
      sendTeleop({ type: 'home', side: teleopSide, profile: teleopProfile }).catch(report);
    }
  }

  function bindEvents() {
    bind('teleop-home-all', 'click', () => sendTeleop({ type: 'home', side: 'both', profile: teleopProfile }));
    el('teleop-hover').addEventListener('click', (event) => {
      const val = Number((event.target as Element).closest('button')?.dataset.hover);
      if (!Number.isFinite(val)) return;
      teleopHoverM = val;
      for (const btn of el('teleop-hover').querySelectorAll('button'))
        btn.setAttribute('aria-pressed', String(Number(btn.dataset.hover) === val));
    });
    el('teleop-motion').addEventListener('click', (event) => {
      const val = (event.target as Element).closest('button')?.dataset.motion;
      if (val !== 'arc' && val !== 'direct') return;
      teleopMotion = val;
      for (const btn of el('teleop-motion').querySelectorAll('button'))
        btn.setAttribute('aria-pressed', String(btn.dataset.motion === val));
    });
    el('teleop-speed').addEventListener('click', (event) => {
      const val = (event.target as Element).closest('button')?.dataset.profile as SpeedProfile | undefined;
      if (!val) return;
      teleopProfile = val;
      for (const btn of el('teleop-speed').querySelectorAll('button'))
        btn.setAttribute('aria-pressed', String(btn.dataset.profile === val));
    });
    el('teleop-frame').addEventListener('click', (event) => {
      const val = (event.target as Element).closest('button')?.dataset.frame as MotionFrame | undefined;
      if (!val) return;
      teleopFrame = val;
      handRemote.refreshPreview();
      for (const btn of el('teleop-frame').querySelectorAll('button'))
        btn.setAttribute('aria-pressed', String(btn.dataset.frame === val));
    });
    el('teleop-hud').addEventListener('click', (event) => {
      const val = (event.target as Element).closest('button')?.dataset.hud;
      if (val !== 'off' && val !== 'grid') return;
      teleopHudGrid = val === 'grid';
      for (const btn of el('teleop-hud').querySelectorAll('button'))
        btn.setAttribute('aria-pressed', String(btn.dataset.hud === val));
      placeTeleopTags();
    });
    const syncGizmoDensity = () => {
      host.view.setTeleopDensity(teleopGizmoDensity);
      for (const btn of el('teleop-gizmo').querySelectorAll('button'))
        btn.setAttribute('aria-pressed', String(btn.dataset.gizmo === teleopGizmoDensity));
      placeTeleopTags();
    };
    syncGizmoDensity();
    el('teleop-gizmo').addEventListener('click', (event) => {
      const val = (event.target as Element).closest('button')?.dataset.gizmo as OverlayDensity | undefined;
      if (val !== 'off' && val !== 'minimal' && val !== 'full') return;
      teleopGizmoDensity = val;
      localStorage.setItem('ymir-teleop-gizmo', val);
      syncGizmoDensity();
    });
    bind('teleop-contact-stop', 'click', () => {
      teleopContactStop = !teleopContactStop;
      el('teleop-contact-stop').setAttribute('aria-pressed', String(teleopContactStop));
      updateTeleopUI(host.current);
    });
    bind('teleop-slip-stop', 'click', () => {
      teleopSlipStop = !teleopSlipStop;
      el('teleop-slip-stop').setAttribute('aria-pressed', String(teleopSlipStop));
    });
    bind('teleop-release-lift', 'click', () => {
      teleopReleaseLift = !teleopReleaseLift;
      el('teleop-release-lift').setAttribute('aria-pressed', String(teleopReleaseLift));
    });
    el('teleop-camera-bar').addEventListener('click', (event) => {
      const btn = (event.target as Element).closest('button');
      if (!btn) return;
      if (btn.dataset.cam) {
        const cam = btn.dataset.cam as CameraPreset | 'head';
        teleopCamera = cam;
        if (cam === 'head') setMode('head');
        else {
          setMode('orbit');
          host.view.setCameraPreset(cam);
        }
        if (host.current) updateTeleopUI(host.current);
        return;
      }
    });
    el('teleop-panel').addEventListener('click', (event) => {
      const btn = (event.target as Element).closest('button');
      if (!btn) return;
      if (btn.dataset.select) {
        setTeleopSide(btn.dataset.select as TeleopTargetSide);
        return;
      }
      if (btn.id === 'teleop-stop') {
        sendTeleop({ type: 'stop', side: 'both' }, false).catch(report);
      }
    });
    // Viewport pointer interaction: in Teleop mode, drag 3D gizmos (XY/Z) or click to hover above a surface;
    // otherwise a non-dragging click pins the joint under the cursor.
    let pressed: { x: number; y: number; button: number } | undefined;
    const canvas = el('canvas');
    const stage = el('stage');
    const setStageCursor = (cls?: 'teleop-hover-xy' | 'teleop-hover-z' | 'teleop-drag-xy' | 'teleop-drag-z') => {
      stage.classList.remove('teleop-hover-xy', 'teleop-hover-z', 'teleop-drag-xy', 'teleop-drag-z');
      if (cls) stage.classList.add(cls);
    };
    canvas.addEventListener(
      'pointerdown',
      (e) => {
        if (host.builderActive) return;
        pressed = { x: e.clientX, y: e.clientY, button: e.button };
        if (host.workspace === 'teleop' && e.button === 0 && host.current?.teleop && !operatorBlocked()) {
          const hit = host.view.pickTeleopGizmo(e.clientX, e.clientY);
          if (hit) {
            const anchor: Vec3 =
              hit.side === 'coop'
                ? [
                    (host.current.teleop.left.target[0] + host.current.teleop.right.target[0]) * 0.5,
                    (host.current.teleop.left.target[1] + host.current.teleop.right.target[1]) * 0.5,
                    (host.current.teleop.left.target[2] + host.current.teleop.right.target[2]) * 0.5,
                  ]
                : [...host.current.teleop[hit.side].target];
            const isRot = hit.kind.startsWith('rot-');
            const startHit = isRot ? undefined : host.view.teleopDragPoint(e.clientX, e.clientY, hit.kind as 'xy' | 'z', anchor);
            if (isRot || startHit) {
              e.stopImmediatePropagation();
              if (hit.side !== 'coop' && teleopSide !== 'both') setTeleopSide(hit.side);
              teleopDrag = {
                side: hit.side,
                kind: hit.kind,
                anchor,
                startHit,
                startX: e.clientX,
                startY: e.clientY,
                lastSent: 0,
              };
              host.view.setControlsEnabled(false);
              host.view.setTeleopHover(undefined);
              host.view.setTeleopHighlight(hit, hit);
              setStageCursor(hit.kind === 'z' ? 'teleop-drag-z' : 'teleop-drag-xy');
              try {
                canvas.setPointerCapture(e.pointerId);
              } catch {
                /* Synthetic events in tests may have no active pointer. */
              }
            }
          }
        }
      },
      { capture: true },
    );
    canvas.addEventListener('pointermove', (e) => {
      if (host.builderActive) return;
      if (operatorBlocked()) endTeleopDrag(e.pointerId);
      if (teleopDrag) {
        const now = performance.now();
        if (now - teleopDrag.lastSent < 28) return;
        const { anchor, startHit, kind, side, startX, startY } = teleopDrag;
        teleopDrag.lastSent = now;
        if (kind.startsWith('rot-')) {
          const deg = Math.round(((e.clientX - startX) - (e.clientY - startY)) * 0.35);
          const turn =
            kind === 'rot-bend' ? { bend: deg } : kind === 'rot-sway' ? { sway: deg } : { twist: deg };
          if (handRemote.staging) {
            handRemote.applyStageGizmoDelta(undefined, turn);
          } else if (side !== 'coop') {
            streamTeleopLive({ side, turnRateDegS: turn });
          }
          return;
        }
        const hit = host.view.teleopDragPoint(e.clientX, e.clientY, kind as 'xy' | 'z', anchor);
        if (!hit || !startHit) return;
        const delta: Vec3 =
          kind === 'xy' ? [hit[0] - startHit[0], hit[1] - startHit[1], 0] : [0, 0, hit[2] - startHit[2]];
        if (handRemote.staging) {
          handRemote.applyStageGizmoDelta(delta);
          return;
        }
        if (side === 'coop') {
          void execTeleopIR({
            format: 'ymir-ir@1',
            name: 'live:coop_drag',
            replace: true,
            entry: 'drag',
            modes: {
              drag: {
                arms: [{ side: 'coop', frame: 'table', move: { delta }, profile: teleopProfile }],
                on: [{ when: { kind: 'reached' }, to: { done: true } }],
              },
            },
          }).catch(report);
          teleopDrag.startHit = hit;
          return;
        }
        const center: Vec3 = [anchor[0] + delta[0], anchor[1] + delta[1], anchor[2] + delta[2]];
        sendTeleop({
          type: 'move',
          side,
          center,
          motion: 'direct',
          profile: teleopProfile,
          stopOnSlip: teleopSlipStop,
        }).catch(report);
        return;
      }
      if (host.workspace === 'teleop' && e.buttons === 0 && host.current?.teleop && !operatorBlocked()) {
        const gizmo = host.view.pickTeleopGizmo(e.clientX, e.clientY);
        if (gizmo?.side !== teleopHoverGizmo?.side || gizmo?.kind !== teleopHoverGizmo?.kind) {
          teleopHoverGizmo = gizmo;
          host.view.setTeleopHighlight(gizmo, undefined);
        }
        if (gizmo) {
          host.view.setTeleopHover(undefined);
          setStageCursor(gizmo.kind === 'z' ? 'teleop-hover-z' : 'teleop-hover-xy');
          return;
        }
        setStageCursor(undefined);
        const surface = host.view.pickTeleopSurface(e.clientX, e.clientY, teleopHoverM);
        host.view.setTeleopHover(surface ? { ...surface, side: resolveClickSide(surface.point) } : undefined);
      }
    });
    const endTeleopDrag = (pointerId?: number) => {
      if (!teleopDrag) return;
      teleopDrag = undefined;
      host.view.setControlsEnabled(true);
      host.view.setTeleopHighlight(undefined, undefined);
      setStageCursor(undefined);
      if (pointerId !== undefined) {
        try {
          canvas.releasePointerCapture(pointerId);
        } catch {
          /* ignore */
        }
      }
    };
    canvas.addEventListener('pointerup', (e) => {
      if (host.builderActive) return;
      if (teleopDrag) {
        endTeleopDrag(e.pointerId);
        pressed = undefined;
        return;
      }
      const start = pressed;
      pressed = undefined;
      if (!start || start.button !== 0 || Math.hypot(e.clientX - start.x, e.clientY - start.y) > 4) return;
      if (host.workspace === 'teleop' && !e.altKey && host.current?.teleop) {
        if (operatorBlocked()) return;
        const surface = host.view.pickTeleopSurface(e.clientX, e.clientY, teleopHoverM);
        if (surface) {
          const side = resolveClickSide(surface.point);
          sendTeleop({
            type: 'move',
            side,
            center: surface.hover,
            motion: teleopMotion,
            profile: teleopProfile,
            until: teleopContactStop ? 'contact' : 'reached',
            stopOnSlip: teleopSlipStop,
          }).catch(report);
        }
        return;
      }
      host.pin(host.view.pick(e.clientX, e.clientY));
    });
    canvas.addEventListener('pointercancel', (e) => endTeleopDrag(e.pointerId));
    canvas.addEventListener('pointerleave', () => {
      if (!teleopDrag) {
        teleopHoverGizmo = undefined;
        host.view.setTeleopHighlight(undefined, undefined);
        host.view.setTeleopHover(undefined);
        setStageCursor(undefined);
      }
    });
    canvas.addEventListener(
      'wheel',
      (e) => {
        if (host.workspace !== 'teleop' || !e.shiftKey || !host.current?.teleop || operatorBlocked()) return;
        e.preventDefault();
        e.stopImmediatePropagation();
        if (handRemote.staging) {
          handRemote.key(e.deltaY < 0 ? 'q' : 'e', false);
          return;
        }
        const dz = e.deltaY < 0 ? 0.01 : -0.01;
        sendTeleop({
          type: 'nudge',
          side: teleopSide,
          deltaM: [0, 0, dz],
          frame: teleopFrame,
          profile: teleopProfile,
          until: teleopContactStop ? 'contact' : 'reached',
          stopOnSlip: teleopSlipStop,
        }).catch(report);
      },
      { capture: true, passive: false },
    );
  }

  function setCamera(v: ViewMode) {
    teleopCamera = v === 'head' ? 'head' : teleopCamera === 'head' ? 'iso' : teleopCamera;
    for (const btn of el('teleop-camera-bar').querySelectorAll<HTMLButtonElement>('button'))
      btn.setAttribute('aria-pressed', String(btn.dataset.cam === teleopCamera));
  }

  return {
    bindEvents, keydown, setCamera, placeTeleopTags, updateTeleopUI, sendTeleop, execTeleopIR, previewDraft,
    reset: () => handRemote.reset(),
    get camera() { return teleopCamera; },
    set paused(value: boolean) { teleopUserPaused = value; },
  };
}

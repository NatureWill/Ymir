import type { Vec3 } from '../sim/contract';
import type {
  AnchorRef,
  ArmObjective,
  ControlMode,
  DigitObjective,
  DigitRole,
  HandObjective,
  Invariant,
  ManipulationIR,
  Transition,
} from '../ir/schema';
import {
  digits,
  gripForces,
  gripModes,
  type ApproachMode,
  type Digit,
  type GripForce,
  type GripMode,
  type MotionFrame,
  type SpeedProfile,
  type TeleopHandState,
  type TeleopSide,
  type TeleopTargetSide,
} from '../task/teleop';
import type { CompiledPreviewReply, Frame, LiveStreamCommand } from './protocol';
import type { Key } from './locale';

const el = (id: string) => document.getElementById(id)!;
const button = (id: string) => el(id) as HTMLButtonElement;
const signed = (v: number) => (v > 0 ? '+' : '') + v;

const digitLabels: Record<Digit, Key> = {
  thumb: 'remoteThumb',
  index: 'remoteIndex',
  middle: 'remoteMiddle',
  ring: 'remoteRing',
  pinky: 'remotePinky',
};

const postureLabels: Record<GripMode, Key> = {
  tip: 'gripTip',
  pinch: 'gripPinch',
  wrap: 'gripWrap',
  clasp: 'gripClasp',
  point: 'gripPoint',
  hook: 'gripHook',
  cup: 'gripCup',
  blade: 'gripBlade',
};

const forceLabels: Record<GripForce, Key> = {
  soft: 'forceSoft',
  med: 'forceMed',
  firm: 'forceFirm',
};

const roleLabels: Record<DigitRole, Key> = {
  active: 'roleActive',
  support: 'roleSupport',
  probe: 'roleProbe',
  tuck: 'roleTuck',
};

type StageAxis = 'x' | 'y' | 'z' | 'bend' | 'sway' | 'twist' | 'ox' | 'oy' | 'oz';
type DigitField = 'tipZ' | 'curl' | 'spread' | 'tip';
type FieldKey = StageAxis | DigitField;
type TriggerKind = 'reached' | 'contact' | 'held';

const LIMITS: Record<FieldKey, number> = {
  x: 120,
  y: 120,
  z: 120,
  bend: 60,
  sway: 60,
  twist: 90,
  ox: 200,
  oy: 200,
  oz: 200,
  tipZ: 40,
  curl: 100,
  spread: 25,
  tip: 35,
};

const FIELD_UNIT: Record<FieldKey, string> = {
  x: 'mm',
  y: 'mm',
  z: 'mm',
  bend: '°',
  sway: '°',
  twist: '°',
  ox: 'mm',
  oy: 'mm',
  oz: 'mm',
  tipZ: 'mm',
  curl: '%',
  spread: '°',
  tip: '°',
};

interface DigitDraft {
  role: DigitRole;
  tipZ: number;
  curl: number;
  spread: number;
  tip: number;
}

interface StagedStep {
  id: string;
  label: string;
  mode: ControlMode;
  trigger: TriggerKind;
}

class StageDraft {
  axes: Record<StageAxis, number> = { x: 0, y: 0, z: 0, bend: 0, sway: 0, twist: 0, ox: 0, oy: 0, oz: 0 };
  pivot: 'grasp' | 'wrist' | 'tip' | 'offset' = 'grasp';
  synergy?: GripMode;
  apertureMm?: number;
  force?: GripForce;
  selectedDigit: Digit = 'index';
  trigger: TriggerKind = 'reached';
  digits = new Map<Digit, DigitDraft>(
    digits.map((d) => [d, { role: 'active', tipZ: 0, curl: 0, spread: 0, tip: 0 }]),
  );
  dirty = false;

  get offset(): Vec3 {
    return [this.axes.ox / 1000, this.axes.oy / 1000, this.axes.oz / 1000];
  }

  hasEdits(): boolean {
    const a = this.axes;
    const armEdited = !!(a.x || a.y || a.z || a.bend || a.sway || a.twist);
    const handEdited = this.synergy !== undefined || this.apertureMm !== undefined || this.force !== undefined;
    const digitEdited = digits.some((d) => {
      const dd = this.digits.get(d)!;
      return dd.role !== 'active' || dd.tipZ !== 0 || dd.curl !== 0 || dd.spread !== 0 || dd.tip !== 0;
    });
    return armEdited || handEdited || digitEdited;
  }

  toMode(side: TeleopTargetSide, opts: RemoteOptions): ControlMode {
    const a = this.axes;
    const armSide = side === 'both' ? 'coop' : side;
    const anchor: AnchorRef =
      this.pivot === 'offset'
        ? { offset: this.offset }
        : this.pivot === 'tip'
          ? { tip: this.selectedDigit }
          : this.pivot;
    const hasMove = !!(a.x || a.y || a.z);
    const hasTurn = !!(a.bend || a.sway || a.twist);
    const arms: ArmObjective[] = [];
    if (hasMove || hasTurn) {
      arms.push({
        side: armSide,
        anchor,
        frame: opts.frame,
        ...(hasMove && { move: { delta: [a.x / 1000, a.y / 1000, a.z / 1000] } }),
        ...(hasTurn && {
          turn: {
            delta: {
              ...(a.bend && { bendDeg: a.bend }),
              ...(a.sway && { swayDeg: a.sway }),
              ...(a.twist && { twistDeg: a.twist }),
            },
          },
        }),
        profile: opts.profile,
      });
    }

    const activeSide: TeleopSide = side === 'right' ? 'right' : 'left';
    const digitObjs: DigitObjective[] = [];
    const supportDigits: Digit[] = [];
    const probeDigits: Digit[] = [];
    for (const d of digits) {
      const dd = this.digits.get(d)!;
      if (dd.role === 'support') supportDigits.push(d);
      if (dd.role === 'probe') probeDigits.push(d);
      const hasTrim = !!(dd.curl || dd.spread || dd.tip);
      const hasTip = dd.tipZ !== 0;
      if (dd.role !== 'active' || hasTrim || hasTip) {
        digitObjs.push({
          digits: [d],
          role: dd.role,
          ...(hasTip && { tipDeltaM: [0, 0, dd.tipZ / 1000] }),
          ...(hasTrim && {
            trim: {
              ...(dd.curl && { curl: dd.curl / 100 }),
              ...(dd.spread && { spreadDeg: dd.spread }),
              ...(dd.tip && { tipDeg: dd.tip }),
            },
          }),
        });
      }
    }

    const hands: HandObjective[] = [];
    if (this.synergy !== undefined || this.apertureMm !== undefined || this.force !== undefined || digitObjs.length) {
      const targetSides: TeleopSide[] = side === 'both' ? ['left', 'right'] : [activeSide];
      for (const s of targetSides) {
        hands.push({
          side: s,
          ...(this.synergy !== undefined && { synergy: this.synergy }),
          ...(this.apertureMm !== undefined && { apertureM: this.apertureMm / 1000 }),
          ...(this.force !== undefined && { force: this.force }),
          ...(digitObjs.length && s === activeSide && { digits: digitObjs }),
        });
      }
    }

    const invariants: Invariant[] = [];
    if (opts.slip) {
      const slipSides: TeleopSide[] = side === 'both' ? ['left', 'right'] : [activeSide];
      for (const s of slipSides) invariants.push({ kind: 'no_slip', side: s });
    }
    if (supportDigits.length > 0) {
      invariants.push({
        kind: 'support',
        side: activeSide,
        of: supportDigits,
        min: supportDigits.length,
      });
    }

    const on: Transition[] = [];
    if (this.trigger === 'contact' || probeDigits.length > 0 || opts.contact) {
      on.push({
        when: {
          kind: 'contact',
          side: activeSide,
          ...(probeDigits.length > 0 && { digits: probeDigits }),
        },
        to: { done: true },
      });
      on.push({
        when: { kind: 'reached' },
        to: probeDigits.length > 0 ? { trap: 'NO_CONTACT', message: 'Probe digits made no contact' } : { done: true },
      });
    } else if (this.trigger === 'held') {
      on.push({ when: { kind: 'held', side: activeSide }, to: { done: true } });
      on.push({ when: { kind: 'timeout', seconds: 3.0 }, to: { trap: 'NO_CONTACT', message: 'Not held' } });
    } else {
      on.push({ when: { kind: 'reached' }, to: { done: true } });
    }

    return {
      ...(arms.length && { arms }),
      ...(hands.length && { hands }),
      ...(invariants.length && { while: invariants }),
      on,
    };
  }
}

export interface RemoteOptions {
  frame: MotionFrame;
  profile: SpeedProfile;
  contact: boolean;
  slip: boolean;
  releaseLift: boolean;
}

export interface RemoteHooks {
  t: (key: Key) => string;
  options: () => RemoteOptions;
  compile: (ir?: ManipulationIR) => Promise<CompiledPreviewReply | undefined>;
  exec: (ir: ManipulationIR) => Promise<Frame>;
  streamLive: (cmd: LiveStreamCommand) => void;
  setApproach: (approach: ApproachMode) => void;
  report: (error: unknown) => void;
}

const FIELD_STEP: Record<FieldKey, number> = {
  x: 10,
  y: 10,
  z: 10,
  bend: 5,
  sway: 5,
  twist: 5,
  ox: 10,
  oy: 10,
  oz: 10,
  tipZ: 5,
  curl: 10,
  spread: 5,
  tip: 5,
};

function buildFieldHtml(key: FieldKey, labelKey: Key | string, stepper = true): string {
  const lim = LIMITS[key];
  const step = FIELD_STEP[key];
  const attrs = `data-stage-field="${key}" min="-${lim}" max="${lim}" step="1" value="0"`;
  const isRaw = labelKey.length <= 2;
  return `<div class="remote-field">
    <label for="remote-${key}" ${isRaw ? '' : `data-i="${labelKey}"`}>${isRaw ? labelKey : ''}</label>
    <div class="remote-stepper">
      ${stepper ? `<button type="button" class="field-nudge" data-field-nudge="${key}:-${step}" aria-label="${key} minus ${step}">−</button>` : ''}
      <div class="remote-value"><input type="number" id="remote-${key}" ${attrs}><span>${FIELD_UNIT[key]}</span></div>
      ${stepper ? `<button type="button" class="field-nudge" data-field-nudge="${key}:${step}" aria-label="${key} plus ${step}">+</button>` : ''}
    </div>
  </div>`;
}

function buildFingerStripHtml(): string {
  return digits
    .map(
      (d) => `<button type="button" class="finger-card" data-digit-node="${d}" data-role="active" data-touch="false" data-edited="false" aria-pressed="${d === 'index'}">
        <span class="finger-top">
          <i class="finger-led" aria-hidden="true"></i>
          <span class="finger-name" data-i="${digitLabels[d]}"></span>
        </span>
        <span class="finger-role-badge" data-role-badge="${d}" data-i="roleActive"></span>
      </button>`,
    )
    .join('');
}

// Unified Live/Stage dexterous arm-hand remote — CUA-friendly precision pendant & direct frontend for ymir-ir@1.
export class TeleopRemote {
  private coupling: 'live' | 'stage' = 'live';
  private side: TeleopTargetSide = 'left';
  private stepMm = 20;
  private stepDeg = 15;
  private tableTopM = 0.5;
  private drafts: Record<'left' | 'right' | 'both', StageDraft> = {
    left: new StageDraft(),
    right: new StageDraft(),
    both: new StageDraft(),
  };
  private steps: StagedStep[] = [];
  private sending = false;
  private frame?: Frame;
  private lastCompile?: CompiledPreviewReply;
  private compileSeq = 0;
  private language = '';

  constructor(private readonly hooks: RemoteHooks) {
    this.mountControls();
    this.bindEvents();
    this.render();
  }

  get staging(): boolean {
    return this.coupling === 'stage';
  }
  get activeHand(): TeleopSide {
    return this.side === 'right' ? 'right' : 'left';
  }
  private get draft(): StageDraft {
    return this.drafts[this.side];
  }

  private mountControls() {
    // Stage spatial fields (ΔXYZ + ΔBend/Sway/Twist + local offset)
    el('remote-stage-xyz').innerHTML =
      buildFieldHtml('x', 'X') + buildFieldHtml('y', 'Y') + buildFieldHtml('z', 'Z');
    el('remote-stage-rot').innerHTML =
      buildFieldHtml('bend', 'remoteBend') +
      buildFieldHtml('sway', 'remoteSway') +
      buildFieldHtml('twist', 'remoteTwist');
    el('remote-offset').innerHTML =
      `<span data-i="remoteLocal"></span>` +
      buildFieldHtml('ox', 'X', false) +
      buildFieldHtml('oy', 'Y', false) +
      buildFieldHtml('oz', 'Z', false);

    // Hand synergy modes + force pills
    el('remote-synergy-bar').innerHTML = gripModes
      .map(
        (m) =>
          `<button type="button" class="tp-pill" data-synergy="${m}" aria-pressed="${m === 'pinch'}" data-i="${postureLabels[m]}"></button>`,
      )
      .join('');
    el('remote-force-bar').innerHTML = gripForces
      .map(
        (f) =>
          `<button type="button" class="tp-pill" data-force="${f}" aria-pressed="${f === 'med'}" data-i="${forceLabels[f]}"></button>`,
      )
      .join('');

    // Clean 5-column tactile finger strip + horizontal role bar + numeric steppers
    el('remote-hand-map').innerHTML = buildFingerStripHtml();
    el('remote-role-bar').innerHTML = (['active', 'support', 'probe', 'tuck'] as const)
      .map(
        (r) =>
          `<button type="button" class="tp-pill role-${r}" data-set-role="${r}" aria-pressed="${r === 'active'}" data-i="${roleLabels[r]}"></button>`,
      )
      .join('');
    el('remote-digit-trims').innerHTML =
      buildFieldHtml('tipZ', 'remoteTipZ') +
      buildFieldHtml('curl', 'remoteCurl') +
      buildFieldHtml('spread', 'remoteSpread') +
      buildFieldHtml('tip', 'remoteTip');
  }

  private applyApertureMm(mm: number) {
    const clamped = Math.max(0, Math.min(135, Math.round(mm)));
    const slider = el('remote-aperture') as HTMLInputElement;
    const num = el('remote-aperture-num') as HTMLInputElement;
    slider.value = String(clamped);
    num.value = String(clamped);
    if (this.coupling === 'live') {
      this.hooks.streamLive({
        side: this.side === 'both' ? 'coop' : this.side,
        apertureM: clamped / 1000,
      });
    } else {
      this.draft.apertureMm = clamped;
      this.markDirty();
    }
  }

  private submitGoto() {
    const state = this.frame?.teleop;
    const h = state?.[this.activeHand];
    const readOr = (id: string, fallbackMm: number) => {
      const inp = el(id) as HTMLInputElement;
      const v = inp.value.trim() === '' ? fallbackMm : Number(inp.value);
      return Number.isFinite(v) ? v : fallbackMm;
    };
    const curX = h ? Math.round(h.measured[0] * 1000) : 450;
    const curY = h ? Math.round(h.measured[1] * 1000) : this.activeHand === 'left' ? 160 : -160;
    const curZ = h ? Math.round((h.measured[2] - this.tableTopM) * 1000) : 180;
    const xMm = Math.max(50, Math.min(950, readOr('remote-goto-x', curX)));
    const yMm = Math.max(-550, Math.min(550, readOr('remote-goto-y', curY)));
    const zMm = Math.max(0, Math.min(550, readOr('remote-goto-z', curZ)));
    const opts = this.hooks.options();
    const ir: ManipulationIR = {
      format: 'ymir-ir@1',
      name: 'live:goto',
      replace: true,
      entry: 'goto',
      modes: {
        goto: {
          arms: [
            {
              side: this.side === 'both' ? 'coop' : this.side,
              anchor:
                this.draft.pivot === 'offset'
                  ? { offset: this.draft.offset }
                  : this.draft.pivot === 'tip'
                    ? { tip: this.draft.selectedDigit }
                    : this.draft.pivot,
              frame: 'table',
              move: { to: [xMm / 1000, yMm / 1000, this.tableTopM + zMm / 1000], path: 'arc' },
              profile: opts.profile,
            },
          ],
          on: [{ when: { kind: 'reached' }, to: { done: true } }],
        },
      },
    };
    void this.hooks.exec(ir).catch(this.hooks.report);
  }

  private bindEvents() {
    // Aperture slider & direct numeric input (mm)
    const apertureInput = el('remote-aperture') as HTMLInputElement;
    apertureInput.oninput = () => this.applyApertureMm(apertureInput.valueAsNumber);
    const apertureNum = el('remote-aperture-num') as HTMLInputElement;
    apertureNum.onchange = () => {
      if (apertureNum.validity.valid && apertureNum.value !== '') this.applyApertureMm(apertureNum.valueAsNumber);
    };

    // Absolute Go-To Enter key submission
    el('remote-goto-bar').addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        this.submitGoto();
      }
    });

    // Stage numeric fields
    el('teleop-panel').addEventListener('input', (e) => {
      const target = e.target as HTMLInputElement;
      const key = target.dataset.stageField as FieldKey | undefined;
      if (!key || !target.validity.valid || target.value === '') return;
      this.setStageField(key, target.valueAsNumber);
    });

    // Click delegation for all buttons inside #teleop-panel
    el('teleop-panel').addEventListener('click', (e) => {
      const b = (e.target as Element).closest('button');
      if (!b) return;
      this.onClick(b);
    });
  }

  private onClick(b: HTMLButtonElement) {
    const {
      control,
      pivot,
      synergy,
      force,
      setRole,
      digitNode,
      stepMm,
      stepDeg,
      liveMove,
      liveZ,
      liveRot,
      aperturePreset,
      apertureStep,
      fieldNudge,
      approach,
      trigger,
      removeStep,
    } = b.dataset;

    if (control === 'live' || control === 'stage') {
      this.coupling = control;
      if (control === 'live') {
        this.lastCompile = undefined;
        void this.hooks.compile(undefined);
      } else {
        this.triggerCompile();
      }
      this.render();
      return;
    }

    if (stepMm) {
      this.stepMm = Number(stepMm);
      this.render();
      return;
    }

    if (stepDeg) {
      this.stepDeg = Number(stepDeg);
      this.render();
      return;
    }

    if (liveMove || liveZ) {
      const stepM = this.stepMm / 1000;
      let delta: Vec3 = [0, 0, 0];
      let tag = 'z';
      if (liveZ) {
        delta = [0, 0, Number(liveZ) * stepM];
      } else if (liveMove) {
        const [axis, dir] = liveMove.split(':');
        const d = Number(dir) * stepM;
        tag = axis;
        delta = axis === 'x' ? [d, 0, 0] : [0, d, 0];
      }
      const opts = this.hooks.options();
      const ir: ManipulationIR = {
        format: 'ymir-ir@1',
        name: `live:${tag}`,
        replace: true,
        entry: 'step',
        modes: {
          step: {
            arms: [
              {
                side: this.side === 'both' ? 'coop' : this.side,
                anchor:
                  this.draft.pivot === 'offset'
                    ? { offset: this.draft.offset }
                    : this.draft.pivot === 'tip'
                      ? { tip: this.draft.selectedDigit }
                      : this.draft.pivot,
                frame: opts.frame,
                move: { delta },
                profile: opts.profile,
              },
            ],
            on: [{ when: { kind: 'reached' }, to: { done: true } }],
          },
        },
      };
      void this.hooks.exec(ir).catch(this.hooks.report);
      return;
    }

    if (b.id === 'remote-goto-go') {
      this.submitGoto();
      return;
    }

    if (liveRot) {
      const [axis, dir] = liveRot.split(':');
      const deg = Number(dir) * this.stepDeg;
      const opts = this.hooks.options();
      const delta =
        axis === 'bend'
          ? { bendDeg: deg }
          : axis === 'sway'
            ? { swayDeg: deg }
            : { twistDeg: deg };
      const ir: ManipulationIR = {
        format: 'ymir-ir@1',
        name: `live:${axis}`,
        replace: true,
        entry: 'turn',
        modes: {
          turn: {
            arms: [
              {
                side: this.side === 'both' ? 'coop' : this.side,
                anchor:
                  this.draft.pivot === 'offset'
                    ? { offset: this.draft.offset }
                    : this.draft.pivot === 'tip'
                      ? { tip: this.draft.selectedDigit }
                      : this.draft.pivot,
                turn: { delta },
                profile: opts.profile,
              },
            ],
            on: [{ when: { kind: 'reached' }, to: { done: true } }],
          },
        },
      };
      void this.hooks.exec(ir).catch(this.hooks.report);
      return;
    }

    if (aperturePreset !== undefined) {
      this.applyApertureMm(Number(aperturePreset));
      return;
    }

    if (apertureStep !== undefined) {
      const cur = (el('remote-aperture-num') as HTMLInputElement).valueAsNumber || 0;
      this.applyApertureMm(cur + Number(apertureStep));
      return;
    }

    if (fieldNudge) {
      const [key, deltaStr] = fieldNudge.split(':');
      const k = key as FieldKey;
      const cur = k in this.draft.axes ? this.draft.axes[k as StageAxis] : this.draft.digits.get(this.draft.selectedDigit)![k as DigitField];
      this.setStageField(k, cur + Number(deltaStr));
      return;
    }

    if (approach) {
      this.hooks.setApproach(approach as ApproachMode);
      return;
    }

    if (pivot === 'grasp' || pivot === 'wrist' || pivot === 'tip' || pivot === 'offset') {
      this.draft.pivot = pivot;
      if (this.staging) this.markDirty();
      else this.render();
      return;
    }

    if (synergy) {
      const mode = synergy as GripMode;
      if (this.coupling === 'live') {
        this.hooks.streamLive({ side: this.side === 'both' ? 'coop' : this.side, synergy: mode });
      } else {
        this.draft.synergy = mode;
        this.markDirty();
      }
      return;
    }

    if (force) {
      const f = force as GripForce;
      if (this.coupling === 'live') {
        this.hooks.streamLive({ side: this.side === 'both' ? 'coop' : this.side, force: f });
      } else {
        this.draft.force = f;
        this.markDirty();
      }
      return;
    }

    if (digitNode) {
      this.draft.selectedDigit = digitNode as Digit;
      this.render();
      return;
    }

    if (setRole) {
      const role = setRole as DigitRole;
      const d = this.draft.selectedDigit;
      this.draft.digits.get(d)!.role = role;
      if (this.coupling === 'live') {
        this.hooks.streamLive({ side: this.activeHand, digitRole: { digit: d, role } });
      } else {
        this.markDirty();
      }
      this.render();
      return;
    }

    if (trigger === 'reached' || trigger === 'contact' || trigger === 'held') {
      this.draft.trigger = trigger;
      this.markDirty();
      return;
    }

    if (removeStep !== undefined) {
      const idx = Number(removeStep);
      if (idx >= 0 && idx < this.steps.length) {
        this.steps.splice(idx, 1);
        this.triggerCompile();
        this.render();
      }
      return;
    }

    if (b.id === 'remote-add-step') {
      this.pushCurrentStep();
      return;
    }
    if (b.id === 'remote-copy-ir') {
      const ir = this.buildProgram();
      if (ir) void navigator.clipboard?.writeText(JSON.stringify(ir, null, 2));
      return;
    }
    if (b.id === 'remote-clear') {
      this.drafts[this.side] = new StageDraft();
      this.steps = [];
      this.lastCompile = undefined;
      void this.hooks.compile(undefined);
      this.render();
      return;
    }
    if (b.id === 'remote-run') {
      void this.executeStaged().catch(this.hooks.report);
    }
  }

  private setStageField(key: FieldKey, value: number) {
    const clamped = Math.max(-LIMITS[key], Math.min(LIMITS[key], Math.round(value)));
    if (key in this.draft.axes) {
      this.draft.axes[key as StageAxis] = clamped;
    } else {
      this.draft.digits.get(this.draft.selectedDigit)![key as DigitField] = clamped;
    }
    this.markDirty();
  }

  // Receive 3D Gizmo delta edits when dragging in Stage mode.
  applyStageGizmoDelta(deltaM?: Vec3, turnDeltaDeg?: { bend?: number; sway?: number; twist?: number }) {
    if (!this.staging) return;
    if (deltaM) {
      this.draft.axes.x = Math.max(-LIMITS.x, Math.min(LIMITS.x, Math.round(deltaM[0] * 1000)));
      this.draft.axes.y = Math.max(-LIMITS.y, Math.min(LIMITS.y, Math.round(deltaM[1] * 1000)));
      this.draft.axes.z = Math.max(-LIMITS.z, Math.min(LIMITS.z, Math.round(deltaM[2] * 1000)));
    }
    if (turnDeltaDeg) {
      if (turnDeltaDeg.bend !== undefined)
        this.draft.axes.bend = Math.max(-LIMITS.bend, Math.min(LIMITS.bend, Math.round(turnDeltaDeg.bend)));
      if (turnDeltaDeg.sway !== undefined)
        this.draft.axes.sway = Math.max(-LIMITS.sway, Math.min(LIMITS.sway, Math.round(turnDeltaDeg.sway)));
      if (turnDeltaDeg.twist !== undefined)
        this.draft.axes.twist = Math.max(-LIMITS.twist, Math.min(LIMITS.twist, Math.round(turnDeltaDeg.twist)));
    }
    this.markDirty();
  }

  // Keyboard shortcuts work consistently in both Live and Stage modes.
  key(k: string, fine: boolean): boolean {
    const map: Record<string, [StageAxis, number]> = {
      w: ['x', 1],
      s: ['x', -1],
      a: ['y', 1],
      d: ['y', -1],
      q: ['z', 1],
      e: ['z', -1],
      r: ['twist', 1],
      f: ['twist', -1],
      t: ['bend', 1],
      g: ['bend', -1],
      c: ['sway', 1],
      z: ['sway', -1],
    };
    if (!map[k]) return false;
    const [axis, sign] = map[k];
    const step = fine ? 1 : axis === 'x' || axis === 'y' || axis === 'z' ? 10 : 5;
    if (this.staging) {
      this.setStageField(axis, this.draft.axes[axis] + sign * step);
      return true;
    }
    const opts = this.hooks.options();
    const isLin = axis === 'x' || axis === 'y' || axis === 'z';
    const ir: ManipulationIR = {
      format: 'ymir-ir@1',
      name: `live:key_${k}`,
      replace: true,
      entry: 'step',
      modes: {
        step: {
          arms: [
            {
              side: this.side === 'both' ? 'coop' : this.side,
              anchor: 'grasp',
              frame: opts.frame,
              ...(isLin
                ? {
                    move: {
                      delta: [
                        axis === 'x' ? (sign * step) / 1000 : 0,
                        axis === 'y' ? (sign * step) / 1000 : 0,
                        axis === 'z' ? (sign * step) / 1000 : 0,
                      ],
                    },
                  }
                : {
                    turn: {
                      delta: {
                        ...(axis === 'bend' && { bendDeg: sign * step }),
                        ...(axis === 'sway' && { swayDeg: sign * step }),
                        ...(axis === 'twist' && { twistDeg: sign * step }),
                      },
                    },
                  }),
              profile: opts.profile,
            },
          ],
          on: [{ when: { kind: 'reached' }, to: { done: true } }],
        },
      },
    };
    void this.hooks.exec(ir).catch(this.hooks.report);
    return true;
  }

  private pushCurrentStep() {
    if (!this.draft.hasEdits()) return;
    const idx = this.steps.length + 1;
    const mode = this.draft.toMode(this.side, this.hooks.options());
    const a = this.draft.axes;
    const parts = [
      (a.x || a.y || a.z) && `Δ(${a.x},${a.y},${a.z})mm`,
      (a.bend || a.sway || a.twist) && `↻(${a.bend},${a.sway},${a.twist})°`,
      this.draft.apertureMm !== undefined && `${this.draft.apertureMm}mm`,
      this.draft.synergy,
    ].filter(Boolean);
    this.steps.push({
      id: `step_${idx}`,
      label: parts.join(' · ') || `step_${idx}`,
      mode,
      trigger: this.draft.trigger,
    });
    this.drafts[this.side] = new StageDraft();
    this.triggerCompile();
    this.render();
  }

  buildProgram(): ManipulationIR | undefined {
    const all: StagedStep[] = [...this.steps];
    if (this.draft.hasEdits()) {
      all.push({
        id: `step_${all.length + 1}`,
        label: 'current',
        mode: this.draft.toMode(this.side, this.hooks.options()),
        trigger: this.draft.trigger,
      });
    }
    if (all.length === 0) return undefined;
    const modes: Record<string, ControlMode> = {};
    for (let i = 0; i < all.length; i++) {
      const cur = structuredClone(all[i].mode);
      const next = i < all.length - 1 ? { mode: all[i + 1].id } : { done: true as const };
      if (cur.on?.length) {
        for (const tr of cur.on) {
          if ('done' in tr.to) tr.to = next;
        }
      } else {
        cur.on = [{ when: { kind: 'reached' }, to: next }];
      }
      modes[all[i].id] = cur;
    }
    return {
      format: 'ymir-ir@1',
      name: 'webui_staged',
      entry: all[0].id,
      modes,
    };
  }

  private markDirty() {
    this.draft.dirty = true;
    this.render();
    this.triggerCompile();
  }

  refreshPreview() {
    if (this.staging) this.triggerCompile();
  }

  private triggerCompile() {
    const ir = this.buildProgram();
    const seq = ++this.compileSeq;
    if (!ir) {
      this.lastCompile = undefined;
      void this.hooks.compile(undefined);
      this.renderFeedback();
      return;
    }
    void this.hooks
      .compile(ir)
      .then((res) => {
        if (seq !== this.compileSeq) return;
        this.lastCompile = res;
        this.renderFeedback();
      })
      .catch(this.hooks.report);
  }

  private async executeStaged() {
    const ir = this.buildProgram();
    if (!ir || this.sending) return;
    this.sending = true;
    this.renderFeedback();
    try {
      await this.hooks.compile(undefined);
      await this.hooks.exec(ir);
      this.draft.dirty = false;
    } finally {
      this.sending = false;
      this.renderFeedback();
    }
  }

  reset() {
    this.drafts = { left: new StageDraft(), right: new StageDraft(), both: new StageDraft() };
    this.steps = [];
    this.lastCompile = undefined;
    this.frame = undefined;
    void this.hooks.compile(undefined);
    this.render();
  }

  stop() {
    this.draft.dirty = false;
    void this.hooks.compile(undefined);
    this.renderFeedback();
  }

  update(frame: Frame, side: TeleopTargetSide, tableTopM: number) {
    this.frame = frame;
    this.tableTopM = tableTopM;
    if (this.side !== side) {
      this.side = side;
      this.render();
      if (this.staging) this.triggerCompile();
    }
    if (document.documentElement.lang !== this.language) {
      this.language = document.documentElement.lang;
      this.render();
    }
    const state = frame.teleop;
    if (!state) return;
    const h = state[this.activeHand];
    const [x, y] = h.measured;
    const height = (hand: TeleopHandState) => Math.round((hand.measured[2] - tableTopM) * 1000);
    const xMm = Math.round(x * 1000);
    const yMm = Math.round(y * 1000);
    const zMm = height(h);
    const apMm = Math.round((h.apertureM ?? 0) * 1000);
    el('teleop-active-coords').textContent =
      side === 'both'
        ? `L ${height(state.left)} · R ${height(state.right)} mm`
        : `X ${xMm}  Y ${yMm}  Z ${zMm} · ${apMm}mm`;

    // Update live Z height readout & Go-To placeholders
    el('remote-live-z-val').textContent = `Z ${zMm}`;
    (el('remote-goto-x') as HTMLInputElement).placeholder = String(xMm);
    (el('remote-goto-y') as HTMLInputElement).placeholder = String(yMm);
    (el('remote-goto-z') as HTMLInputElement).placeholder = String(zMm);

    // Sync live hand telemetry to UI when in Live mode
    if (this.coupling === 'live') {
      const apInput = el('remote-aperture') as HTMLInputElement;
      const apNum = el('remote-aperture-num') as HTMLInputElement;
      if (document.activeElement !== apInput && document.activeElement !== apNum) {
        apInput.value = String(apMm);
        apNum.value = String(apMm);
      }
      for (const b of el('remote-synergy-bar').querySelectorAll<HTMLButtonElement>('button')) {
        b.setAttribute('aria-pressed', String(b.dataset.synergy === h.mode));
      }
      for (const b of el('remote-force-bar').querySelectorAll<HTMLButtonElement>('button')) {
        b.setAttribute('aria-pressed', String(b.dataset.force === h.force));
      }
    }

    // Update tactile contact & live role indicators on the 5-column finger strip
    for (const node of el('remote-hand-map').querySelectorAll<HTMLButtonElement>('[data-digit-node]')) {
      const d = node.dataset.digitNode as Digit;
      const idx = digits.indexOf(d);
      const touch = h.digitsContact[idx] === true || h.freshContacts.includes(d);
      node.dataset.touch = String(touch);
      const role = this.coupling === 'live' ? h.digitRoles[idx] : this.draft.digits.get(d)!.role;
      node.dataset.role = role;
      const badge = node.querySelector<HTMLElement>('[data-role-badge]');
      if (badge) badge.textContent = this.hooks.t(roleLabels[role]);
    }

    this.renderFeedback();
  }

  private render() {
    const isStage = this.staging;
    el('teleop-panel').dataset.side = this.side;
    el('teleop-panel').dataset.coupling = this.coupling;

    for (const b of el('remote-mode').querySelectorAll<HTMLButtonElement>('button')) {
      b.setAttribute('aria-pressed', String(b.dataset.control === this.coupling));
    }
    for (const b of el('remote-step-mm').querySelectorAll<HTMLButtonElement>('button')) {
      b.setAttribute('aria-pressed', String(Number(b.dataset.stepMm) === this.stepMm));
    }
    for (const b of el('remote-step-deg').querySelectorAll<HTMLButtonElement>('button')) {
      b.setAttribute('aria-pressed', String(Number(b.dataset.stepDeg) === this.stepDeg));
    }
    el('remote-step-readout').textContent = `${this.stepMm} mm`;

    el('remote-live-spatial').hidden = isStage;
    el('remote-stage-spatial').hidden = !isStage;
    el('remote-digit-trims').hidden = !isStage;
    el('remote-sequence').hidden = !isStage;
    el('remote-actions').hidden = !isStage;
    el('live-hint').hidden = isStage;

    const d = this.draft;
    for (const b of el('remote-pivot').querySelectorAll<HTMLButtonElement>('button')) {
      b.setAttribute('aria-pressed', String(b.dataset.pivot === d.pivot));
    }
    el('remote-offset').hidden = d.pivot !== 'offset';

    // Sync Stage field values
    for (const inp of el('teleop-panel').querySelectorAll<HTMLInputElement>('input[data-stage-field]')) {
      const key = inp.dataset.stageField as FieldKey;
      const val = key in d.axes ? d.axes[key as StageAxis] : d.digits.get(d.selectedDigit)![key as DigitField];
      if (inp.valueAsNumber !== val) inp.value = String(val);
    }

    // Sync 5-column finger strip selection, role badges, and edited indicator
    for (const node of el('remote-hand-map').querySelectorAll<HTMLButtonElement>('[data-digit-node]')) {
      const dig = node.dataset.digitNode as Digit;
      const dd = d.digits.get(dig)!;
      node.setAttribute('aria-pressed', String(dig === d.selectedDigit));
      node.dataset.role = dd.role;
      node.dataset.edited = String(dd.tipZ !== 0 || dd.curl !== 0 || dd.spread !== 0 || dd.tip !== 0);
      const badge = node.querySelector<HTMLElement>('[data-role-badge]');
      if (badge) badge.textContent = this.hooks.t(roleLabels[dd.role]);
    }
    const selRole = d.digits.get(d.selectedDigit)!.role;
    for (const b of el('remote-role-bar').querySelectorAll<HTMLButtonElement>('button')) {
      b.setAttribute('aria-pressed', String(b.dataset.setRole === selRole));
    }
    el('remote-selected-digit-label').textContent = this.hooks.t(digitLabels[d.selectedDigit]);

    if (isStage) {
      for (const b of el('remote-synergy-bar').querySelectorAll<HTMLButtonElement>('button')) {
        b.setAttribute('aria-pressed', String(b.dataset.synergy === d.synergy));
      }
      for (const b of el('remote-force-bar').querySelectorAll<HTMLButtonElement>('button')) {
        b.setAttribute('aria-pressed', String(b.dataset.force === d.force));
      }
      for (const b of el('remote-trigger-bar').querySelectorAll<HTMLButtonElement>('button')) {
        b.setAttribute('aria-pressed', String(b.dataset.trigger === d.trigger));
      }
      // Render staged IR sequence chips
      el('remote-step-list').innerHTML = this.steps
        .map(
          (s, i) => `<li class="remote-step-item">
            <span class="step-idx">${i + 1}</span>
            <span class="step-label">${s.label}</span>
            <span class="step-trig">${s.trigger}</span>
            <button type="button" class="icon step-del" data-remove-step="${i}" aria-label="Remove">×</button>
          </li>`,
        )
        .join('');
    }

    this.renderFeedback();
  }

  private renderFeedback() {
    const { t } = this.hooks;
    const status = el('remote-status');
    const detail = el('remote-error');
    const runBtn = button('remote-run');
    const addBtn = button('remote-add-step');
    const copyBtn = button('remote-copy-ir');

    const teleop = this.frame?.teleop;
    const h = teleop?.[this.activeHand];
    const ex = teleop?.execution;
    const active = ex && ex.status !== 'done' && ex.status !== 'trapped' && ex.status !== 'rejected';

    const hasProgram = this.steps.length > 0 || this.draft.hasEdits();
    const compileBlocked = this.lastCompile !== undefined && !this.lastCompile.ok;
    runBtn.disabled = this.sending || !!active || !hasProgram || compileBlocked;
    addBtn.disabled = !this.draft.hasEdits() || compileBlocked;
    copyBtn.disabled = !hasProgram;

    if (this.staging && !active && !this.sending) {
      if (!hasProgram) {
        status.textContent = t('remoteStageHint');
        status.dataset.tone = '';
        detail.textContent = '';
        return;
      }
      if (this.lastCompile) {
        const errs = this.lastCompile.diagnostics.filter((d) => d.severity === 'error');
        const warns = this.lastCompile.diagnostics.filter((d) => d.severity === 'warning');
        if (errs.length > 0) {
          status.textContent = `✗ ${errs[0].code}`;
          status.dataset.tone = 'error';
          detail.textContent = errs[0].message;
        } else if (warns.length > 0) {
          status.textContent = `⚠ ${warns[0].code} · ~${this.lastCompile.estimatedDurationS.toFixed(1)}s`;
          status.dataset.tone = 'busy';
          detail.textContent = warns[0].message;
        } else {
          const nModes = this.steps.length + (this.draft.hasEdits() ? 1 : 0);
          status.textContent = `✓ IR OK · ${nModes} mode${nModes > 1 ? 's' : ''} · ~${this.lastCompile.estimatedDurationS.toFixed(1)}s`;
          status.dataset.tone = 'success';
          detail.textContent = '';
        }
        return;
      }
    }

    if (ex) {
      if (ex.status === 'trapped' && ex.trap) {
        status.textContent = `TRAP ${ex.trap.code} @ ${ex.trap.mode}`;
        status.dataset.tone = 'error';
        detail.textContent = ex.trap.detail ?? '';
        return;
      }
      if (ex.status === 'done') {
        status.textContent = `#${ex.id} · ${ex.reason ?? 'done'} (${ex.modeHistory.length} mode${ex.modeHistory.length > 1 ? 's' : ''})`;
        status.dataset.tone = 'success';
        detail.textContent = '';
        return;
      }
      if (active) {
        status.textContent = `#${ex.id} · ${ex.activeMode ?? ex.status}`;
        status.dataset.tone = 'busy';
        detail.textContent = '';
        return;
      }
    }

    if (h) {
      const err = ['collision', 'unreachable', 'stall', 'slipped', 'support_lost'].includes(h.stopReason);
      status.textContent = h.held
        ? t('teleopHeld')
        : h.contact
          ? t('teleopContact')
          : h.stopReason === 'moving'
            ? t('remoteActive')
            : t('teleopIdle');
      status.dataset.tone = err ? 'error' : h.held ? 'success' : '';
      detail.textContent = h.stopDetail ?? '';
    }
  }
}

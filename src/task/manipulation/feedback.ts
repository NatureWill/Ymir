import { type Vec3 } from '../../sim/contract';
import { DIGITS } from '../../robot/grip';
import type { Measurement } from '../../sim/measurement';
import { digits, type Digit, type Precision } from './action';
import type { TeleopLimb } from '../../ir/hand';

export function describeAxisDelta(v: Vec3) {
  const [ax, ay, az] = v.map(Math.abs);
  const [name, val] =
    ax >= ay && ax >= az ? ['X', v[0]] : ay >= az ? ['Y', v[1]] : ['Z', v[2]];
  const mm = Math.round(Math.abs(val) * 1000);
  return `${val >= 0 ? '+' : '-'}${name} ${mm}mm`;
}

export function updateContacts(hand: TeleopLimb) {
  const latched = hand.latched;
  hand.latched = DIGITS.map(() => false);
  // Smooth 4-period hold on per-digit contact telemetry to avoid 1-tick UI flicker.
  for (let d = 0; d < 5; d++) {
    hand.digitHold[d] = latched[d] ? 4 : Math.max(0, hand.digitHold[d] - 1);
    hand.digitsContact[d] = hand.digitHold[d] > 0;
  }
  hand.contact = hand.digitsContact.some(Boolean);
  // Smooth only a grasp already witnessed in one sample on one object.
  hand.gripHold = hand.gripLatched ? 4 : Math.max(0, hand.gripHold - 1);
  hand.gripLatched = false;
  hand.held = hand.gripHold > 0;
  return latched;
}

function gripContact(mode: TeleopLimb['mode'], mask: number) {
  const thumb = mask & 1;
  const fingers = mask >> 1;
  switch (mode) {
    case 'tip': return Boolean(thumb && (fingers & 1));
    case 'pinch': return Boolean(thumb && (fingers & 3));
    case 'wrap':
    case 'clasp': return Boolean(thumb && fingers);
    case 'hook':
    case 'cup': return Boolean(fingers & (fingers - 1)); // At least two non-thumb bits.
    case 'point':
    case 'blade': return false;
  }
}

// Keep identities inside control. Only digit names and guard outcomes reach the agent.
export function sampleContacts(hand: TeleopLimb, measured: Measurement) {
  hand.fresh.fill(false);
  hand.contactsByObject.length = measured.objects.length;
  for (let i = 0; i < measured.objects.length; i++) {
    const { robot } = measured.objects[i];
    let mask = 0;
    if (robot.length) hand.links.forEach((link, d) => {
      if (robot.some(name => name.startsWith(link))) {
        hand.fresh[d] = hand.latched[d] = true;
        mask |= 1 << d;
      }
    });
    hand.contactsByObject[i] = mask;
    if (mask && gripContact(hand.mode, mask)) hand.gripLatched = true;
  }
}

export function supports(mask: number, rule: NonNullable<Precision['support']>) {
  const touches = (digit: Digit) => Boolean(mask & (1 << digits.indexOf(digit)));
  return (rule.all ?? []).every(touches) && rule.of.filter(touches).length >= rule.min;
}

// Detect new touches at the physics rate, independent of the UI's four-period hold.
export class ContactGuard {
  private readonly objects: number[];
  private readonly previous: boolean[];
  private missed = 0;
  touched?: Digit;
  constructor(private readonly hand: TeleopLimb, private readonly action: Precision) {
    const rule = action.support;
    this.objects = rule ? hand.contactsByObject.flatMap((mask, i) => supports(mask, rule) ? [i] : []) : [];
    this.previous = [...hand.fresh];
  }
  get supported() {
    const rule = this.action.support;
    return !rule || this.objects.some(i => supports(this.hand.contactsByObject[i], rule));
  }
  sample(period: number) {
    this.missed = this.supported ? 0 : this.missed + 1;
    if (this.missed >= period) return 'support_lost';
    for (const d of this.action.contactDigits ?? []) {
      const index = digits.indexOf(d);
      if (!this.previous[index] && this.hand.fresh[index]) this.touched ??= d;
      this.previous[index] = this.hand.fresh[index];
    }
    if (this.touched) return 'contact';
  }
}

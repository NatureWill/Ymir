import type { Workcell } from '../sim/contract';

// Key sounds in the workbench. A key of an instrument, a moving part named by its pitch such as c4, fs4 or bb3,
// sounds when its measured joint goes down past a fraction of its travel and falls silent when it comes back up.
// The sound is presentation only: it follows the frames the page shows, in a live run and in a replay, and never
// enters the episode, the policy's observation or the recording. Nothing sounds before the evaluator first clicks
// or presses a key on the page, as browsers require, so a page driven only through window.ymir stays silent.

// The MIDI note number of a key named by its pitch, or undefined for another part.
export function pitch(name: string) {
  const match = /^([a-g])(s|b)?(\d)$/.exec(name);
  if (!match) return;
  const step = { c: 0, d: 2, e: 4, f: 5, g: 7, a: 9, b: 11 }[match[1] as 'c'];
  return 12 * (Number(match[3]) + 1) + step + (match[2] === 's' ? 1 : match[2] === 'b' ? -1 : 0);
}
interface Key {
  object: number;
  joint: number;
  name: string;
  hz: number;
  // The joint position below which the key is down.
  threshold: number;
}
// A frame that advances further than this is a jump, such as a reset or a long step, and sounds nothing.
const jumpTicks = 120;

export class KeySounds {
  muted: boolean;
  // The notes this page has started, for inspection: the key, its frequency, the frame's tick and the audio time.
  readonly started: { key: string; hz: number; tick: number; at: number }[] = [];
  private context?: AudioContext;
  private output?: GainNode;
  private analyser?: AnalyserNode;
  private keys: Key[] = [];
  private voices = new Map<string, { gain: GainNode; oscillators: OscillatorNode[] }>();
  private tick = -1;
  constructor(muted: boolean) {
    this.muted = muted;
  }
  // The keyed objects of a scene, in task order, with the fraction of travel at which a key counts as down.
  scene(objects: (Workcell['objects'][number] | undefined)[], downFraction: (object: number) => number) {
    this.silence();
    this.tick = -1;
    this.keys = objects.flatMap((entry, object) =>
      (entry?.joints ?? []).flatMap(({ name, range: [low, high] }, joint) => {
        const note = pitch(name);
        return note === undefined
          ? []
          : [{ object, joint, name, hz: 440 * 2 ** ((note - 69) / 12), threshold: high - downFraction(object) * (high - low) }];
      })
    );
  }
  get keyed() {
    return this.keys.length > 0;
  }
  // Opens the audio output on the evaluator's first gesture.
  start() {
    if (this.context) return void this.context.resume();
    this.context = new AudioContext();
    this.analyser = this.context.createAnalyser();
    this.output = this.context.createGain();
    this.output.gain.value = 0.25;
    this.output.connect(this.analyser);
    this.analyser.connect(this.context.destination);
  }
  mute(muted: boolean) {
    this.muted = muted;
    if (muted) this.silence();
  }
  // Follows the measured key joints of one shown frame.
  frame(tick: number, joints: number[][] | undefined) {
    const advanced = tick > this.tick && tick - this.tick <= jumpTicks && this.tick >= 0;
    this.tick = tick;
    for (const key of this.keys) {
      const down = (joints?.[key.object]?.[key.joint] ?? 0) <= key.threshold,
        sounding = this.voices.has(key.name);
      if (down && !sounding && advanced && !this.muted && this.context) this.press(key, tick);
      else if (!down && sounding) this.release(key.name);
    }
  }
  // The output's root mean square level now, from its analyser.
  level() {
    if (!this.analyser) return 0;
    const data = new Float32Array(this.analyser.fftSize);
    this.analyser.getFloatTimeDomainData(data);
    return Math.sqrt(data.reduce((sum, v) => sum + v * v, 0) / data.length);
  }
  state() {
    return { muted: this.muted, audio: this.context?.state ?? 'closed', started: [...this.started], level: this.level() };
  }
  // A plucked tone: a triangle wave with a quieter octave above, a 5 ms attack and a decay over two seconds.
  private press(key: Key, tick: number) {
    const context = this.context!,
      now = context.currentTime,
      gain = context.createGain();
    gain.gain.setValueAtTime(0, now);
    gain.gain.linearRampToValueAtTime(0.6, now + 0.005);
    gain.gain.exponentialRampToValueAtTime(0.05, now + 2);
    gain.connect(this.output!);
    const oscillators = [
      [key.hz, 'triangle', 1],
      [2 * key.hz, 'sine', 0.25],
    ].map(([hz, type, level]) => {
      const oscillator = context.createOscillator(),
        partial = context.createGain();
      oscillator.type = type as OscillatorType;
      oscillator.frequency.value = hz as number;
      partial.gain.value = level as number;
      oscillator.connect(partial).connect(gain);
      oscillator.start(now);
      return oscillator;
    });
    this.voices.set(key.name, { gain, oscillators });
    this.started.push({ key: key.name, hz: key.hz, tick, at: now });
  }
  private release(name: string) {
    const voice = this.voices.get(name)!;
    this.voices.delete(name);
    if (!this.context) return;
    const now = this.context.currentTime;
    voice.gain.gain.cancelAndHoldAtTime(now);
    voice.gain.gain.setTargetAtTime(0, now, 0.04);
    for (const oscillator of voice.oscillators) oscillator.stop(now + 0.3);
  }
  private silence() {
    for (const name of [...this.voices.keys()]) this.release(name);
  }
}

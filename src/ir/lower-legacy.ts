import type { ManipulationIntent, TeleopSide, TeleopTargetSide } from '../task/manipulation/action';
import type {
  AnchorRef,
  ArmObjective,
  ControlMode,
  DigitObjective,
  Invariant,
  ManipulationIR,
  Transition,
} from './schema';

function sidesOf(side: TeleopTargetSide): TeleopSide[] {
  return side === 'both' ? ['left', 'right'] : [side];
}

function guardsOf(
  sides: TeleopSide[],
  action: {
    guardCollision?: boolean;
    guardReach?: boolean;
    guardStall?: boolean;
    stopOnSlip?: boolean;
  },
): Invariant[] {
  const out: Invariant[] = [];
  if (action.guardCollision !== undefined) out.push({ kind: 'no_collision', enabled: action.guardCollision });
  if (action.guardReach !== undefined) out.push({ kind: 'within_reach', enabled: action.guardReach });
  if (action.guardStall !== undefined) out.push({ kind: 'no_stall', enabled: action.guardStall });
  if (action.stopOnSlip) {
    for (const side of sides) out.push({ kind: 'no_slip', side });
  }
  return out;
}

// Losslessly lower legacy TeleopAction / ManipulationIntent into ymir-ir@1.
export function lowerLegacyIntent(intent: ManipulationIntent): ManipulationIR {
  const base = {
    format: 'ymir-ir@1' as const,
    name: `legacy:${intent.type}`,
    ...(intent.replace !== undefined && { replace: intent.replace }),
  };

  switch (intent.type) {
    case 'stop':
      return {
        ...base,
        entry: 'stop',
        modes: {
          stop: {
            law: { kind: 'stop', side: intent.side },
            ...(intent.timeoutS !== undefined && { timeoutS: intent.timeoutS }),
          },
        },
      };

    case 'home':
      return {
        ...base,
        entry: 'home',
        modes: {
          home: {
            law: {
              kind: 'home',
              side: intent.side,
              ...(intent.profile !== undefined && { profile: intent.profile }),
              ...(intent.speed !== undefined && { speed: intent.speed }),
            },
            ...(intent.timeoutS !== undefined && { timeoutS: intent.timeoutS }),
            on: [{ when: { kind: 'reached' }, to: { done: true } }],
          },
        },
      };

    case 'move': {
      const arm: ArmObjective = {
        side: intent.side,
        anchor: 'grasp',
        move: { to: [...intent.center], path: intent.motion ?? 'arc' },
        ...(intent.approach !== undefined ||
        intent.yawDeg !== undefined ||
        intent.pitchDeg !== undefined ||
        intent.rollDeg !== undefined
          ? {
              turn: {
                ...(intent.approach !== undefined && { approach: intent.approach }),
                ...(intent.yawDeg !== undefined && { yawDeg: intent.yawDeg }),
                ...(intent.pitchDeg !== undefined && { pitchDeg: intent.pitchDeg }),
                ...(intent.rollDeg !== undefined && { rollDeg: intent.rollDeg }),
              },
            }
          : {}),
        ...(intent.profile !== undefined && { profile: intent.profile }),
        ...(intent.speed !== undefined && { speed: intent.speed }),
      };
      const on: Transition[] = [];
      if (intent.until === 'contact') {
        on.push({ when: { kind: 'contact', side: intent.side }, to: { done: true } });
      }
      on.push({ when: { kind: 'reached' }, to: { done: true } });
      const invs = guardsOf([intent.side], intent);
      return {
        ...base,
        entry: 'move',
        modes: {
          move: {
            arms: [arm],
            ...(invs.length && { while: invs }),
            on,
            ...(intent.timeoutS !== undefined && { timeoutS: intent.timeoutS }),
          },
        },
      };
    }

    case 'orient': {
      const sides = sidesOf(intent.side);
      const anchor: AnchorRef = intent.pivotOffsetM ? { offset: [0, 0, -intent.pivotOffsetM] } : 'grasp';
      const arms: ArmObjective[] = sides.map((side) => ({
        side,
        anchor,
        turn: {
          ...(intent.approach !== undefined && { approach: intent.approach }),
          ...(intent.yawDeg !== undefined && { yawDeg: intent.yawDeg }),
          ...(intent.pitchDeg !== undefined && { pitchDeg: intent.pitchDeg }),
          ...(intent.rollDeg !== undefined && { rollDeg: intent.rollDeg }),
        },
        ...(intent.profile !== undefined && { profile: intent.profile }),
        ...(intent.speed !== undefined && { speed: intent.speed }),
      }));
      const invs = guardsOf(sides, intent);
      return {
        ...base,
        entry: 'orient',
        modes: {
          orient: {
            arms,
            ...(invs.length && { while: invs }),
            on: [{ when: { kind: 'reached' }, to: { done: true } }],
            ...(intent.timeoutS !== undefined && { timeoutS: intent.timeoutS }),
          },
        },
      };
    }

    case 'grip': {
      const sides = sidesOf(intent.side);
      const hands = sides.map((side) => ({
        side,
        ...(intent.mode !== undefined && { synergy: intent.mode }),
        ...(intent.closure !== undefined && { closure: intent.closure }),
        ...(intent.force !== undefined && { force: intent.force }),
      }));
      // Two-stage gentle release + retract becomes a clean 2-mode sequential graph.
      if (intent.closure !== undefined && intent.closure < 0.25 && intent.retractM && intent.retractM > 0) {
        const releaseOn: Transition[] = sides.map((side) => ({
          when: { kind: 'released', side },
          to: { mode: 'retract' },
        }));
        releaseOn.push({ when: { kind: 'reached' }, to: { mode: 'retract' } });
        return {
          ...base,
          entry: 'release',
          modes: {
            release: {
              hands,
              on: releaseOn,
              ...(intent.timeoutS !== undefined && { timeoutS: intent.timeoutS }),
            },
            retract: {
              arms: sides.map((side) => ({
                side,
                anchor: 'grasp',
                frame: 'table',
                move: { delta: [0, 0, intent.retractM!] },
                profile: 'slow',
              })),
              on: [{ when: { kind: 'reached' }, to: { done: true } }],
              ...(intent.timeoutS !== undefined && { timeoutS: intent.timeoutS }),
            },
          },
        };
      }
      return {
        ...base,
        entry: 'grip',
        modes: {
          grip: {
            hands,
            on: [{ when: { kind: 'reached' }, to: { done: true } }],
            ...(intent.timeoutS !== undefined && { timeoutS: intent.timeoutS }),
          },
        },
      };
    }

    case 'nudge': {
      const sides = sidesOf(intent.side);
      const w = intent.wrist;
      const anchor: AnchorRef = w
        ? w.pivot === 'grip'
          ? 'grasp'
          : Array.isArray(w.pivot)
            ? { offset: [w.pivot[0], w.pivot[1], w.pivot[2]] }
            : 'wrist'
        : intent.pivotOffsetM
          ? { offset: [0, 0, -intent.pivotOffsetM] }
          : 'grasp';
      const hasArm = Boolean(
        intent.deltaM?.some(Boolean) ||
          w ||
          intent.deltaYawDeg !== undefined ||
          intent.deltaPitchDeg !== undefined ||
          intent.deltaRollDeg !== undefined,
      );
      const arms: ArmObjective[] | undefined = hasArm
        ? sides.map((side) => ({
            side,
            anchor,
            frame: intent.frame ?? 'table',
            ...(intent.deltaM && { move: { delta: [...intent.deltaM] } }),
            ...(w
              ? {
                  turn: {
                    delta: {
                      ...(w.bendDeg !== undefined && { bendDeg: w.bendDeg }),
                      ...(w.swayDeg !== undefined && { swayDeg: w.swayDeg }),
                      ...(w.twistDeg !== undefined && { twistDeg: w.twistDeg }),
                    },
                  },
                }
              : intent.deltaYawDeg !== undefined ||
                  intent.deltaPitchDeg !== undefined ||
                  intent.deltaRollDeg !== undefined
                ? {
                    turn: {
                      delta: {
                        // Legacy yaw/pitch/roll delta mapped cleanly when wrist is absent.
                        ...(intent.deltaPitchDeg !== undefined && { bendDeg: intent.deltaPitchDeg }),
                        ...(intent.deltaRollDeg !== undefined && { swayDeg: intent.deltaRollDeg }),
                        ...(intent.deltaYawDeg !== undefined && { twistDeg: intent.deltaYawDeg }),
                      },
                    },
                  }
                : {}),
            ...(intent.profile !== undefined && { profile: intent.profile }),
            ...(intent.speed !== undefined && { speed: intent.speed }),
          }))
        : undefined;

      const digitObjs: DigitObjective[] = [];
      for (const g of intent.fingers ?? []) {
        digitObjs.push({
          digits: [...g.digits],
          role: 'active',
          trim: {
            ...(g.curlDelta !== undefined && { curl: g.curlDelta }),
            ...(g.spreadDeg !== undefined && { spreadDeg: g.spreadDeg }),
            ...(g.tipDeg !== undefined && { tipDeg: g.tipDeg }),
          },
        });
      }
      const hands =
        digitObjs.length > 0 && intent.side !== 'both' ? [{ side: intent.side, digits: digitObjs }] : undefined;

      const invs = guardsOf(sides, intent);
      if (intent.support && intent.side !== 'both') {
        invs.push({
          kind: 'support',
          side: intent.side,
          ...(intent.support.all && { all: [...intent.support.all] }),
          of: [...intent.support.of],
          min: intent.support.min,
        });
      }
      const on: Transition[] = [];
      if (intent.until === 'contact') {
        if (intent.contactDigits && intent.side !== 'both') {
          on.push({
            when: { kind: 'contact', side: intent.side, digits: [...intent.contactDigits] },
            to: { done: true },
          });
          on.push({ when: { kind: 'reached' }, to: { trap: 'NO_CONTACT', message: 'No contact on requested digits' } });
        } else {
          for (const side of sides) {
            on.push({ when: { kind: 'contact', side }, to: { done: true } });
          }
          on.push({ when: { kind: 'reached' }, to: { done: true } });
        }
      } else {
        on.push({ when: { kind: 'reached' }, to: { done: true } });
      }
      const mode: ControlMode = {
        ...(arms && { arms }),
        ...(hands && { hands }),
        ...(invs.length && { while: invs }),
        on,
        ...(intent.timeoutS !== undefined && { timeoutS: intent.timeoutS }),
      };
      return { ...base, entry: 'nudge', modes: { nudge: mode } };
    }
  }
}

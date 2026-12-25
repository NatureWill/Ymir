// What a program that embeds the workbench adds to it, as tests/browser.ts builds it with YMIR_WORKBENCH: a rule, how
// the workbench presents it, its strings in both languages, and a task on an object of the fixture library.
import { addRule } from '../../src/sim/rules';
import { index, type Rule } from '../../src/sim/rules/rule';
import { addPresentation, mm } from '../../src/web/goals';
import { addStrings, type Key } from '../../src/web/locale';
import { addTask } from '../../src/web/tasks';

// The button of the object stands released: pressed in by at most maxPressM.
interface ReleasedGoal {
  type: 'released@1';
  object: string;
  maxPressM: number;
}
const released: Rule<ReleasedGoal, 'pressM'> = {
  names: 'object',
  metrics: { pressM: 'number' },
  start(goal, scene) {
    const slot = index(scene, goal.object);
    return {
      observe() {},
      summary(m) {
        const pressM = -m.objects[slot].joints![0],
          success = pressM <= goal.maxPressM;
        return { success, reason: success ? 'button_released' : 'button_held_down', metrics: { pressM } };
      },
    };
  },
};
addRule('released@1', released, {
  type: 'object',
  additionalProperties: false,
  required: ['type', 'maxPressM'],
  properties: {
    type: { const: 'released@1' },
    anytime: { $ref: '#/definitions/anytime' },
    object: { $ref: '#/definitions/name' },
    maxPressM: { type: 'number', minimum: 0 },
  },
});
const en = {
  releaseButton: 'Leave the button alone',
  goalReleased: 'Leave the {object} with its button pressed in by at most {mm} mm.',
  goalReleasedShort: 'Button within {mm} mm',
  button_released: 'The button stands released.',
  button_held_down: 'The button is held down.',
  pressedBy: 'Button pressed in by {mm} mm',
  object_spring_button: 'sprung button',
};
addStrings(en, {
  releaseButton: '不要碰按钮',
  goalReleased: '让{object}的按钮压入不超过 {mm} 毫米。',
  goalReleasedShort: '按钮压入不超过 {mm} 毫米',
  button_released: '按钮处于松开状态。',
  button_held_down: '按钮被压住。',
  pressedBy: '按钮压入 {mm} 毫米',
  object_spring_button: '弹簧按钮',
});
// The fixture reads its strings by their keys without declaring them in AddedStrings, which would add them to the
// types of the whole repository.
const key = (name: keyof typeof en) => name as Key;
addPresentation<ReleasedGoal>('released@1', {
  goal: ({ t, objectName }, { success, object }, short) =>
    t(key(short ? 'goalReleasedShort' : 'goalReleased'))
      .replace('{object}', objectName(object))
      .replace('{mm}', mm(Number(success.maxPressM))),
  metric: ({ t }, _goal, result) => t(key('pressedBy')).replace('{mm}', mm((result as { pressM?: number }).pressM)),
});
addTask(
  {
    schemaVersion: 1,
    id: 'release-button',
    robot: 'rokae-wuji',
    scene: { extends: 'workstation', objects: [{ name: 'spring_button', positionM: [0.55, 0.12, 0.55] }] },
    success: { type: 'released@1', maxPressM: 0.001 },
    episodes: { seeds: [42] },
    horizonTicks: 600,
  },
  key('releaseButton')
);

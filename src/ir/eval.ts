import { InputError } from '../sim/contract';
import { add, clamp, cross, dot, length, scale, sub, unit } from '../task/teachers/limb';
import {
  done,
  goto,
  inHandSwap,
  orbitMove,
  pickAndLift,
  pourAroundPivot,
  probeSurface,
  program,
  seq,
  spiralInsert,
  trap,
} from './builder';
import { readManipulationIR, type ManipulationIR } from './schema';

export interface EvalStateView {
  simTimeS: number;
  tableTopM: number;
  goalMet: boolean;
  left: {
    measured: [number, number, number];
    target: [number, number, number];
    palmDir: [number, number, number];
    jawDir: [number, number, number];
    apertureM: number;
    closure: number;
    mode: string;
    held: boolean;
    contact: boolean;
    freshContacts: string[];
    digitRoles: string[];
    fingersDeg: number[];
  };
  right: {
    measured: [number, number, number];
    target: [number, number, number];
    palmDir: [number, number, number];
    jawDir: [number, number, number];
    apertureM: number;
    closure: number;
    mode: string;
    held: boolean;
    contact: boolean;
    freshContacts: string[];
    digitRoles: string[];
    fingersDeg: number[];
  };
}

export type SkillFn = (...args: unknown[]) => unknown;
export type SkillRegistry = Map<string, SkillFn>;

export interface EvalIRResult {
  program: ManipulationIR;
  definedSkills: string[];
}

const MAX_CODE_LEN = 24_000;

// Pure, isolated JS-to-IR frontend evaluator.
// Works identically in Browser (no filesystem/shell) and Bun CLI; its sole output is a validated ymir-ir@1 IR.
export function evalIRCode(
  code: string,
  state: EvalStateView,
  registry: SkillRegistry,
): EvalIRResult {
  if (typeof code !== 'string' || !code.trim()) {
    throw new InputError('/code', 'Expected non-empty JavaScript code returning a ymir-ir@1 program');
  }
  if (code.length > MAX_CODE_LEN) {
    throw new InputError('/code', `Code exceeds ${MAX_CODE_LEN} character limit`);
  }

  const definedSkills: string[] = [];
  const define = (name: string, fn: (...args: unknown[]) => unknown) => {
    if (typeof name !== 'string' || !/^[a-zA-Z_][a-zA-Z0-9_]*$/.test(name)) {
      throw new InputError('/code', `Invalid skill name "${String(name)}"`);
    }
    if (typeof fn !== 'function') {
      throw new InputError('/code', `define("${name}", fn) requires a function`);
    }
    registry.set(name, fn);
    definedSkills.push(name);
    return fn;
  };

  const skillsProxy = new Proxy<Record<string, SkillFn>>(
    {},
    {
      get(_target, prop) {
        return typeof prop === 'string' ? registry.get(prop) : undefined;
      },
      has(_target, prop) {
        return typeof prop === 'string' && registry.has(prop);
      },
      ownKeys() {
        return [...registry.keys()];
      },
      getOwnPropertyDescriptor(_target, prop) {
        if (typeof prop === 'string' && registry.has(prop)) {
          return { configurable: true, enumerable: true, writable: false, value: registry.get(prop) };
        }
        return undefined;
      },
      set() {
        throw new Error('skills is read-only; use define(name, fn) to register a skill');
      },
    },
  );
  const frozenState = Object.freeze(structuredClone(state));

  // Shadow host/network/DOM/Node globals so model code cannot touch anything outside pure IR synthesis.
  // Note: `eval` is excluded from formal parameters because strict mode forbids naming a parameter `eval`.
  const scope: Record<string, unknown> = {
    state: frozenState,
    skills: skillsProxy,
    define,
    program,
    seq,
    goto,
    done,
    trap,
    probeSurface,
    pourAroundPivot,
    pickAndLift,
    inHandSwap,
    orbitMove,
    spiralInsert,
    add,
    sub,
    scale,
    dot,
    cross,
    length,
    unit,
    clamp,
    // Shadowed host globals:
    window: undefined,
    self: undefined,
    globalThis: undefined,
    document: undefined,
    fetch: undefined,
    XMLHttpRequest: undefined,
    WebSocket: undefined,
    localStorage: undefined,
    sessionStorage: undefined,
    process: undefined,
    Bun: undefined,
    require: undefined,
    importScripts: undefined,
    Function: undefined,
  };
  const argNames = Object.keys(scope);
  const argValues = Object.values(scope);

  let rawResult: unknown;
  try {
    const fn = new Function(...argNames, `"use strict";\n${code}`);
    rawResult = fn(...argValues);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    throw new InputError('/code', `IR code evaluation error: ${msg}`);
  }

  // Allow returning a ProgramBuilder directly without calling .build().
  if (
    rawResult &&
    typeof rawResult === 'object' &&
    'build' in rawResult &&
    typeof (rawResult as { build: unknown }).build === 'function'
  ) {
    rawResult = (rawResult as { build: () => unknown }).build();
  }

  const ir = readManipulationIR(rawResult, '/code');
  return { program: ir, definedSkills };
}

import { defaultBackend } from '../../physics/backend';
import { InputError } from '../../sim/contract';
import type { CliArgs, CliHandler } from './common';

// `e2e`: the cases of a cohort checked against the reference of their engine, calibrated, or compared.
async function e2e(args: CliArgs) {
  const { values, file, extra } = args;
  const { calibrateE2e, checkE2e, compareE2e } = await import('../e2e');
  if (file === 'compare' && extra.length === 2 && !Object.keys(values).length) return compareE2e(extra[0], extra[1]);
  if ((file !== 'check' && file !== 'calibrate') || extra.length || !values.out || (file === 'calibrate' && (values.tier || values.baseline)))
    throw new InputError('/arguments', 'Use e2e check --out NEW_DIRECTORY, e2e calibrate --out NEW_DIRECTORY or e2e compare BEFORE AFTER');
  const options = {
    cohort: values.cohort ?? 'tests/e2e/cohort.json',
    baseline: values.baseline,
    tier: (values.tier ?? 'quick') as 'quick' | 'full',
    physics: values.physics?.split(',') ?? [defaultBackend],
    jobs: Number(values.jobs ?? 4),
    out: values.out,
    // An embedding program's cases run through that program, where its rules and teachers are registered.
    entry: Bun.main,
  };
  return file === 'check' ? checkE2e(options) : calibrateE2e(options);
}
// `bench`: the quick episodes of a cohort timed on one engine, and a result as rows beside a base.
async function bench(args: CliArgs) {
  const { values, file, extra } = args;
  const { readBench, reportBench, runBench } = await import('../bench');
  if (file === 'report' && extra.length === 1 && Object.keys(values).every((key) => key === 'compare')) {
    const read = async (path: string) => {
      if (!(await Bun.file(path).exists())) throw new InputError('/result', `No result at ${path}`);
      return readBench(await Bun.file(path).json());
    };
    return reportBench(await read(extra[0]), values.compare === undefined ? undefined : await read(values.compare));
  }
  if (file !== 'run' || extra.length || !values.out || values.compare !== undefined)
    throw new InputError('/arguments', 'Use bench run --out NEW_DIRECTORY, or bench report RESULT.json [--compare BASE.json]');
  return runBench({
    cohort: values.cohort ?? 'tests/e2e/cohort.json',
    physics: values.physics ?? defaultBackend,
    rounds: Number(values.rounds ?? 5),
    out: values.out,
    entry: Bun.main,
  });
}
export const handlers: Record<string, CliHandler> = { e2e, bench };

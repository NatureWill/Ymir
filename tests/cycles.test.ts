import { expect, test } from 'bun:test';
import { Glob } from 'bun';
import { readFileSync } from 'node:fs';
import { dirname, join, normalize } from 'node:path';

// The import graph of src/: every static, type-only, re-exporting and dynamic import of one module by another.
const root = join(import.meta.dir, '..');
const files = [...new Glob('src/**/*.ts').scanSync(root)].sort();
const known = new Set(files);
const specifier =
  /\b(?:import|export)\b[^'";]*?\bfrom\s*['"]([^'"]+)['"]|\bimport\s*['"]([^'"]+)['"]|\bimport\s*\(\s*['"]([^'"]+)['"]/g;
const imports = new Map(
  files.map((file) => {
    const targets = new Set<string>();
    for (const [, from, bare, dynamic] of readFileSync(join(root, file), 'utf8').matchAll(specifier)) {
      const path = from ?? bare ?? dynamic;
      if (!path.startsWith('.')) continue;
      const base = normalize(join(dirname(file), path));
      const target = [base, base + '.ts', join(base, 'index.ts')].find((candidate) => known.has(candidate));
      if (target && target !== file) targets.add(target);
    }
    return [file, [...targets]] as const;
  })
);

// Tarjan's strongly connected components. A component of more than one module is a circular dependency.
function cycles(): string[][] {
  const index = new Map<string, number>(),
    low = new Map<string, number>(),
    stack: string[] = [],
    stacked = new Set<string>(),
    found: string[][] = [];
  const visit = (file: string) => {
    index.set(file, index.size);
    low.set(file, index.get(file)!);
    stack.push(file);
    stacked.add(file);
    for (const target of imports.get(file)!) {
      if (!index.has(target)) {
        visit(target);
        low.set(file, Math.min(low.get(file)!, low.get(target)!));
      } else if (stacked.has(target)) low.set(file, Math.min(low.get(file)!, index.get(target)!));
    }
    if (low.get(file) !== index.get(file)) return;
    const component = stack.splice(stack.lastIndexOf(file));
    for (const member of component) stacked.delete(member);
    if (component.length > 1) found.push(component.sort());
  };
  for (const file of files) if (!index.has(file)) visit(file);
  return found;
}

test('no modules of src/ import one another in a circle', () => {
  expect(files.length).toBeGreaterThan(100);
  expect(cycles()).toEqual([]);
});

// The layers that only ever import downward: the IR stands below the tasks that run on it, and the simulation
// contract and the engines stand below the policies that drive them.
const below: [string, string][] = [
  ['src/ir/', 'src/task/'],
  ['src/sim/', 'src/policy/'],
  ['src/physics/', 'src/policy/'],
];
test('the lower layers of src/ import nothing from the layers above them', () => {
  const upward = below.flatMap(([lower, upper]) =>
    files
      .filter((file) => file.startsWith(lower))
      .flatMap((file) => imports.get(file)!.filter((target) => target.startsWith(upper)).map((target) => `${file} -> ${target}`))
  );
  expect(upward).toEqual([]);
});

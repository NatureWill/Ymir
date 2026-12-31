import { readFileSync } from 'node:fs';

// Check tracked paths and text without printing matches or storing private names in this repository.
const files = Bun.spawnSync(['git', 'ls-files', '-z']);
if (files.exitCode !== 0) throw new Error(files.stderr.toString());
const forbidden = (Bun.env.YMIR_FORBIDDEN_IDENTIFIERS ?? '').toLowerCase().split(/[\s,]+/).filter(Boolean);
const bucket = /\boss:\/\/|(?<![a-z0-9-])(?!example-bucket\.)[a-z0-9-]+\.oss-[a-z0-9-]+\.aliyuncs\.com\b/i;
const privateLabel = /\b(?:internal[-_ ]only|confidential|codename|unreleased[-_ ]robot)\b/i;

for (const path of files.stdout.toString().split('\0').filter(Boolean)) {
  if (path.startsWith('workcells/') && !/^workcells\/(default\.json$|rokae-wuji-20261124\/)/.test(path))
    throw new Error('Unrecognized workcell in the public tree');
  if (/^assets\/hardware\/.*\.zip$/i.test(path) && path !== 'assets/hardware/dex-rokae-wuji-urdf-20261124.zip')
    throw new Error('Unrecognized hardware archive in the public tree');
  const bytes = readFileSync(path);
  const content = bytes.includes(0) ? '' : bytes.toString();
  const text = path + '\n' + content;
  if (bucket.test(text) || (path !== 'scripts/check-public.ts' && privateLabel.test(text)) ||
      forbidden.some((name) => text.toLowerCase().includes(name)))
    throw new Error('Found a restricted identifier or storage location in the public tree');
  if (path.endsWith('.json') && /"robot"\s*:\s*"(?!rokae-wuji"|robot\.json")/.test(content))
    throw new Error('Unrecognized robot in public JSON');
}

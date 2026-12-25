#!/usr/bin/env bash
# Bootstrap the local MuJoCo WASM workbench from any working directory.
set -euo pipefail
cd "$(dirname "$0")/.."

missing=()
for tool in git git-lfs bun uv; do
  if ! command -v "$tool" >/dev/null; then
    missing+=("$tool")
  fi
done
if (( ${#missing[@]} )); then
  if [[ "$(uname -s)" != Darwin ]] || ! command -v brew >/dev/null; then
    echo "Install the missing tools and rerun setup: ${missing[*]}" >&2
    exit 1
  fi
  brew install "${missing[@]/#bun/oven-sh/bun/bun}"
fi

git lfs install --local
git lfs pull --include='assets/hardware/*.zip'

# Keep one local environment per checkout, including on network mounts.
if [[ -L .venv && ! -e .venv ]]; then
  mkdir -p "$(readlink .venv)"
elif [[ ! -e .venv ]]; then
  ln -s "$(mktemp -d /tmp/ymir-venv.XXXXXXXX)" .venv
fi

uv sync --locked
bun install --frozen-lockfile
bun run prepare:workcell
bun run prepare:assets
bun run build
bun run sim validate examples/push.json
bun run sim run examples/drop.json
echo "Setup complete. From the repository root, run: bun run dev" >&2

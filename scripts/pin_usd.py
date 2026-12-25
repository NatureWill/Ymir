"""Print the pinned files of an OpenUSD visual for a catalog mesh geom, found by composing its stage.

The root layer's URL names a pinned revision. The script downloads the layers the root can reach, composes the stage
as the builder does, and prints as JSON the root layer, the other layers the stage uses and the albedo textures of
the meshes at and below the prim, each with its URL, SHA-256 and license. It stores those files in the object cache.

    uv run --locked python scripts/pin_usd.py ROOT_URL --license CC-BY-4.0 [--prim PATH] [--object-cache DIR]
"""

import argparse
import json
import os
import sys
import tempfile
import urllib.request
from hashlib import sha256
from pathlib import Path

import prepare_workcell as builder


def download(url):
    print(f"Downloading {url}", file=sys.stderr)
    with urllib.request.urlopen(url, timeout=300) as response:
        return response.read()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("url", help="https URL of the root layer at a pinned revision")
    parser.add_argument("--license", required=True, help="SPDX license of the files")
    parser.add_argument("--prim", help="draw only the meshes at and below this prim path")
    parser.add_argument("--object-cache", type=Path, default=builder.ROOT / "artifacts/object-cache")
    args = parser.parse_args()
    from pxr import UsdUtils

    base, root = args.url.rsplit("/", 1)
    base += "/"
    files = {root: download(args.url)}
    # Every layer the root can reach under any variant, so that the stage composes as the builder composes it.
    while True:
        with tempfile.TemporaryDirectory() as directory:
            top = Path(directory).resolve()
            for name, content in files.items():
                (top / name).parent.mkdir(parents=True, exist_ok=True)
                (top / name).write_bytes(content)
            unresolved = UsdUtils.ComputeAllDependencies(str(top / root))[2]
            missing = {
                Path(p).resolve().relative_to(top).as_posix()
                for p in unresolved
                if builder.USD_LAYER.search(p) and Path(p).resolve().is_relative_to(top)
            } - set(files)
        if not missing:
            break
        files |= {name: download(base + name) for name in sorted(missing)}
    _, layers, textures = builder.read_usd(files, root, args.url, args.prim)
    files |= {name: download(base + name) for name in sorted(textures)}

    def pin(name):
        content = files[name]
        digest = sha256(content).hexdigest()
        path = args.object_cache / digest
        if not path.is_file():
            args.object_cache.mkdir(parents=True, exist_ok=True)
            staged = path.with_name(f"{digest}.{os.getpid()}.tmp")
            staged.write_bytes(content)
            os.replace(staged, path)
        return {"url": base + name, "sha256": digest, "license": args.license}

    entry = {
        "visual": pin(root),
        "layers": [pin(name) for name in sorted(layers)],
        "textures": [pin(name) for name in sorted(textures)],
        **({"prim": args.prim} if args.prim else {}),
    }
    print(json.dumps(entry, indent=2))


if __name__ == "__main__":
    main()

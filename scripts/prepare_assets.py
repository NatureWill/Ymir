"""Compile an object library: a catalog's objects as MJCF parts with their meshes, apart from any robot.

A host composes a scene from a robot's package and the library its installation names. The repository's catalog,
assets/objects, is the library `objects`, which the installation names. `--assets` names another directory of object
files and `--id` the library they make, for a program that embeds the simulator: it adds that library to the
stations' own through YMIR_LIBRARIES. The library joins the prepared packages: a new object needs no robot build.
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_workcell as build  # noqa: E402

LIBRARY = "objects"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=build.CATALOG, help="The directory of object files")
    parser.add_argument("--id", default=LIBRARY, help="The library's name, which YMIR_LIBRARIES lists")
    parser.add_argument("--output", type=Path, default=build.ROOT / "artifacts/workcell")
    parser.add_argument(
        "--object-cache",
        type=Path,
        default=build.ROOT / "artifacts/object-cache",
        help="Content-addressed downloads of the catalog's pinned mesh files, and the objects compiled from them",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=[],
        help="Compile only these catalog object names (space- or comma-separated)",
    )
    parser.add_argument(
        "--task",
        nargs="+",
        type=Path,
        default=[],
        help="Compile only the catalog objects referenced by these task or scene JSON files",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="With --only or --task, keep objects already present in libraries.json for this library",
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,31}", args.id):
        parser.error("Name the library in lower-case letters, digits and hyphens")
    if not args.assets.is_dir():
        parser.error(f"Missing the object files at {args.assets}")
    assets_dir = args.assets.resolve()
    output_dir = args.output.resolve()
    only = None
    if args.only or args.task:
        available = {p.stem for p in assets_dir.rglob("*.json") if p.is_file()}
        selected = set()
        for raw in args.only:
            for name in raw.split(","):
                name = name.strip()
                if name:
                    selected.add(name)
        if args.task:
            # Tasks may also reference objects from another library (such as Ymir's built-in `objects`);
            # keep only those belonging to `--assets`.
            for name in build.task_object_names(args.task):
                if name in available:
                    selected.add(name)
        if args.merge:
            index = output_dir / "libraries.json"
            if index.is_file():
                existing = json.loads(index.read_text()).get(args.id, {})
                for obj in existing.get("objects", []):
                    if isinstance(obj, dict) and obj.get("name") in available:
                        selected.add(obj["name"])
        if not selected:
            parser.error("No catalog objects matched --only / --task in " + str(assets_dir))
        only = sorted(selected)
    catalog = build.read_catalog(assets_dir, only=only)
    manifest = build.publish_library(output_dir, args.id, catalog, args.object_cache.resolve())
    print(
        json.dumps(
            {
                "library": manifest["id"],
                "package": manifest["packageSha256"],
                "objects": len(manifest["objects"]),
            }
        )
    )


if __name__ == "__main__":
    main()

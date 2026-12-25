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
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,31}", args.id):
        parser.error("Name the library in lower-case letters, digits and hyphens")
    if not args.assets.is_dir():
        parser.error(f"Missing the object files at {args.assets}")
    catalog = build.read_catalog(args.assets.resolve())
    manifest = build.publish_library(args.output.resolve(), args.id, catalog, args.object_cache.resolve())
    print(
        json.dumps(
            {
                "library": manifest["id"],
                "package": manifest["packageSha256"],
                "partsSha256": manifest["partsSha256"],
                "objects": len(manifest["objects"]),
            }
        )
    )


if __name__ == "__main__":
    main()

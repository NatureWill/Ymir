"""Paths, names and value checks that every module of the asset build shares."""

import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OBJECT_NAME = re.compile(r"[a-z][a-z0-9_]{0,31}")
# A pinned file may be one member of a zip archive, named by its path inside the archive.
MEMBER = re.compile(r"(?!.*(^|/)\.\.?(/|$))[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*")


def numbers(value, count, positive=False):
    """Whether a value is a list of count finite numbers, all positive when asked."""
    return (
        isinstance(value, list)
        and len(value) == count
        and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)
            for v in value
        )
        and (not positive or all(v > 0 for v in value))
    )


def check_fields(value, shape, path, field=""):
    """Check parsed JSON against a shape: nested key sets that end in (test, expected) pairs."""
    if isinstance(shape, tuple):
        test, expected = shape
        if test(value):
            return
    else:
        expected = "the keys " + ", ".join(shape)
        if isinstance(value, dict) and set(value) == set(shape):
            prefix = field + "." if field else ""
            for key, inner in shape.items():
                check_fields(value[key], inner, path, prefix + key)
            return
    shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    where = f"{field} in {shown}" if field else shown
    raise ValueError(f"Invalid {where}: expected {expected}")

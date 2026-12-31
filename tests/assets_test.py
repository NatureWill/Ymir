"""Checks of the asset build's package: its modules import one way, and prepare_workcell offers all their names."""

import ast
import subprocess
import sys
import unittest
from graphlib import TopologicalSorter
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import prepare_workcell  # noqa: E402
from assets import library  # noqa: E402

TREES = {p.stem: ast.parse(p.read_text()) for p in (SCRIPTS / "assets").glob("*.py") if p.stem != "__init__"}


class AssetsPackage(unittest.TestCase):
    def test_the_modules_import_each_other_without_a_cycle(self):
        graph = {
            name: {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level}
            for name, tree in TREES.items()
        }
        self.assertLessEqual(set().union(*graph.values()), set(TREES))
        # Raises CycleError on a cycle.
        self.assertEqual(set(TopologicalSorter(graph).static_order()), set(TREES))

    def test_each_module_imports_first_in_a_fresh_interpreter(self):
        for name in TREES:
            with self.subTest(module=name):
                run = subprocess.run(
                    [sys.executable, "-c", f"import assets.{name}"], cwd=SCRIPTS, capture_output=True, text=True
                )
                self.assertEqual(run.returncode, 0, run.stderr)

    def test_prepare_workcell_offers_every_name_the_modules_define(self):
        for module, tree in TREES.items():
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    names = [node.name]
                elif isinstance(node, ast.Assign):
                    names = [target.id for target in node.targets]
                else:
                    continue
                for name in names:
                    with self.subTest(module=module, name=name):
                        self.assertIs(getattr(prepare_workcell, name), getattr(sys.modules[f"assets.{module}"], name))
        for name in ("ConvexHull", "ProcessPoolExecutor", "sha256"):
            self.assertTrue(hasattr(prepare_workcell, name))

    def test_a_name_patched_on_prepare_workcell_reaches_the_build(self):
        original = library.compile_one_object
        with mock.patch.object(prepare_workcell, "compile_one_object") as patched:
            self.assertIs(library.compile_one_object, patched)
        self.assertIs(library.compile_one_object, original)


if __name__ == "__main__":
    unittest.main()

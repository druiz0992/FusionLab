"""Package layers: each group imports only the groups below it.

Read from the source with `ast`, so nothing is imported. The order, from the
bottom: `sensor_stream` (acquisition) and `fusion_viewer` (display) stand alone;
then `recordings`, `inertial`, `vision` (algorithms); `evaluation` and
`visualization` (read algorithm results); `pipelines` (whole runs); `cli`.
"""

import ast
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "src"

# Group -> groups it must never import. A group is a top-level package, or a
# `fusionlab.<name>` subpackage.
FORBIDDEN = {
    "fusion_viewer": {"fusionlab", "sensor_stream"},
    "sensor_stream": {"fusionlab", "fusion_viewer"},
    # Algorithms: no reports, displays, whole runs or viewer. This also keeps
    # diagnostics from feeding estimator decisions (AGENTS.md).
    "fusionlab.vision": {
        "fusionlab.evaluation",
        "fusionlab.visualization",
        "fusionlab.pipelines",
        "fusionlab.cli",
        "fusion_viewer",
    },
    "fusionlab.inertial": {
        "fusionlab.evaluation",
        "fusionlab.visualization",
        "fusionlab.pipelines",
        "fusionlab.cli",
        "fusion_viewer",
    },
    "fusionlab.recordings": {
        "fusionlab.vision",
        "fusionlab.evaluation",
        "fusionlab.visualization",
        "fusionlab.pipelines",
        "fusionlab.cli",
    },
    "fusionlab.evaluation": {
        "fusionlab.visualization",
        "fusionlab.pipelines",
        "fusionlab.cli",
    },
    "fusionlab.visualization": {
        "fusionlab.evaluation",
        "fusionlab.pipelines",
        "fusionlab.cli",
    },
    "fusionlab.pipelines": {"fusionlab.cli"},
}


def group(module: str) -> str:
    """`fusionlab.vision.odometry.pnp` -> `fusionlab.vision`; others: top package."""
    parts = module.split(".")
    return ".".join(parts[:2]) if parts[0] == "fusionlab" else parts[0]


def imported_modules(path: Path) -> set[str]:
    """Absolute names of everything `path` imports (relative imports resolved)."""
    # The package a relative import starts from (for __init__.py: its own).
    package = list(path.relative_to(SOURCE).parent.parts)
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else []
            names.add(".".join(base + ([node.module] if node.module else [])))
    return names


class ImportLayerTests(unittest.TestCase):
    def test_no_group_imports_a_group_above_it(self) -> None:
        violations = []
        for path in sorted(SOURCE.rglob("*.py")):
            if "_pb2" in path.name:
                continue
            module = ".".join(path.relative_to(SOURCE).with_suffix("").parts)
            banned = FORBIDDEN.get(group(module), set())
            for name in imported_modules(path):
                if any(name == b or name.startswith(b + ".") for b in banned):
                    violations.append(f"{module} imports {name}")
        self.assertEqual(violations, [])

    def test_relative_imports_are_resolved(self) -> None:
        # fusion_viewer/cli.py uses relative imports such as `from .api import`.
        viewer = imported_modules(SOURCE / "fusion_viewer" / "cli.py")
        self.assertIn("fusion_viewer.api", viewer)
        self.assertEqual(group("fusionlab.vision.odometry.pnp"), "fusionlab.vision")


if __name__ == "__main__":
    unittest.main()

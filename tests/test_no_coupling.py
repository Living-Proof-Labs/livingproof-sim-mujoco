# SPDX-License-Identifier: Apache-2.0
"""Guard against reintroducing robot, controller, evidence, media, or grading coupling."""

from __future__ import annotations

import ast
import fnmatch
from pathlib import Path
import re
import tomllib

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "livingproof_sim_mujoco"

FORBIDDEN_PATHS = (
    "evidence.py",
    "binding.py",
    "media.py",
    "observations.py",
    "policy.py",
    "adapters.py",
    "robot_topics.py",
    "walk.py",
    "scenario.py",
    "sources.py",
    "pins.py",
    "scenarios",
    "compat",
)

FORBIDDEN_IMPORT_PATTERNS = (
    "livingproof_unitree_g1",
    "livingproof_unitree_go1",
    "livingproof_booster_t1",
    "lpl_*",
    "livingproof_robot",
    "livingproof_evaluator*",
    "livingproof_verifier*",
    "livingproof_scenario_parameters",
    "onnxruntime",
    "onnx",
    "torch",
    "torchvision",
    "mcap",
    "imageio",
    "imageio_ffmpeg",
)

# PyAV is allowed only through the "media" extra and only in these modules (#395).
MEDIA_EXTRA = ("av",)
AV_IMPORTERS = ("src/livingproof_sim_mujoco/screencast.py", "tests/test_screencast.py")

FORBIDDEN_TEXT = (
    "capability-verifier",
    "capability verifier",
    "verification-reports",
    "capability-report",
    "livingproof-verification",
    "unitree-foxglove-sdk",
    "livingproof-hallway-evidence",
    "livingproof-observation-binding",
    "livingproof-hallway-observation",
)


def _norm(name: str) -> str:
    return re.sub(r"[-_]+", "_", name.strip().lower())


def _matches_forbidden_name(name: str) -> bool:
    norm = _norm(name)
    return any(fnmatch.fnmatch(norm, pat) for pat in FORBIDDEN_IMPORT_PATTERNS)


def _literal_module_root(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value:
        return node.value.split(".")[0]
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append(value.value)
            else:
                return None
        text = "".join(parts)
        return text.split(".")[0] if text else None
    return None


def _imported_roots(tree: ast.AST) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                roots.add(node.module.split(".")[0])
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.Call):
            func = node.func
            called = (isinstance(func, ast.Name) and func.id == "import_module") or (
                isinstance(func, ast.Attribute) and func.attr == "import_module"
            )
            if not called:
                continue
            candidates = list(node.args[:1])
            candidates.extend(keyword.value for keyword in node.keywords if keyword.arg == "name")
            for candidate in candidates:
                root = _literal_module_root(candidate)
                if root:
                    roots.add(root)
    return roots


def test_forbidden_files_and_directories_do_not_exist():
    existing = [rel for rel in FORBIDDEN_PATHS if (PKG / rel).exists()]
    assert existing == [], f"Forbidden coupled paths still exist: {existing}"


def test_no_forbidden_imports_in_src_tools_or_tests():
    hits: dict[str, list[str]] = {}
    for folder in (ROOT / "src", ROOT / "tools", ROOT / "tests"):
        for path in sorted(folder.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            bad = sorted(name for name in _imported_roots(tree) if _matches_forbidden_name(name))
            if bad:
                hits[path.relative_to(ROOT).as_posix()] = bad
    assert hits == {}, f"Forbidden imports found: {hits}"


def test_pyproject_has_no_forbidden_dependencies_groups_or_extras():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data.get("project", {})
    optional = project.get("optional-dependencies", {})
    groups = data.get("dependency-groups", {})
    sources = data.get("tool", {}).get("uv", {}).get("sources", {})

    forbidden_keys = {"robots", "torch", "media"}
    # One exception (#395): a "media" extra holding only PyAV for the optional screencast.
    extras = set(optional)
    if {Requirement(item).name for item in optional.get("media", ())} == set(MEDIA_EXTRA):
        extras.discard("media")
    assert not (forbidden_keys & extras), f"Forbidden extras: {set(optional)}"
    assert not (forbidden_keys & set(groups)), f"Forbidden groups: {set(groups)}"

    def _req_names(items: list) -> list[str]:
        out = []
        for item in items:
            if isinstance(item, str):
                out.append(Requirement(item).name)
        return out

    all_names: list[str] = []
    all_names.extend(_req_names(project.get("dependencies", [])))
    for reqs in optional.values():
        all_names.extend(_req_names(reqs))
    for reqs in groups.values():
        all_names.extend(_req_names(reqs))
    all_names.extend(sources.keys())

    bad = sorted({name for name in all_names if _matches_forbidden_name(name)})
    assert bad == [], f"Forbidden names in pyproject.toml: {bad}"


def test_no_forbidden_coupled_strings_in_repo_files():
    files: list[Path] = []
    for folder in (ROOT / "src", ROOT / "tools", ROOT / ".github"):
        if folder.exists():
            files.extend(p for p in folder.rglob("*") if p.is_file())
    files.extend(sorted(ROOT.glob("Taskfile*.yml")))

    hits: dict[str, list[str]] = {}
    for path in sorted(set(files)):
        try:
            text = path.read_text(encoding="utf-8").lower()
        except UnicodeDecodeError:
            continue
        found = [needle for needle in FORBIDDEN_TEXT if needle in text]
        if found:
            hits[path.relative_to(ROOT).as_posix()] = found
    assert hits == {}, f"Forbidden coupled references found: {hits}"


def test_pyav_comes_only_from_the_media_extra():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data.get("project", {})
    places = {"dependencies": project.get("dependencies", [])}
    places.update({f"extra {k}": v for k, v in project.get("optional-dependencies", {}).items()})
    places.update({f"group {k}": v for k, v in data.get("dependency-groups", {}).items()})
    holders = sorted(
        where
        for where, items in places.items()
        if any(isinstance(i, str) and _norm(Requirement(i).name) == "av" for i in items)
    )
    assert holders == ["extra media"]


def test_pyav_is_imported_only_by_the_screencast():
    importers = []
    for folder in (ROOT / "src", ROOT / "tools", ROOT / "tests"):
        for path in sorted(folder.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            if "av" in _imported_roots(tree):
                importers.append(path.relative_to(ROOT).as_posix())
    assert sorted(importers) == sorted(AV_IMPORTERS)

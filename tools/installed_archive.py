# SPDX-License-Identifier: Apache-2.0
"""Prove the MuJoCo evaluator package an environment imports is the installed release archive.

Run with ``python -I`` from the environment under test. The module must sit inside that
environment, so a copy bundled in the shared image, the source tree or a link out of the
environment cannot satisfy the check. The installed package must also carry no world spec
or release manifest: those live in livingproof-worlds.
"""

import sys
from pathlib import Path


def require_inside(module_file, prefix):
    """Return the module path, or refuse one that is not inside the environment prefix."""
    module = Path(module_file).resolve()
    environment = Path(prefix).resolve()
    if not module.is_relative_to(environment):
        raise SystemExit(f"{module} is not inside the environment {environment}")
    return module


WORLD_FILES = ("world.json", "release.json")


def require_no_world_files(package_dir):
    """Refuse an installed package that carries a world spec or release manifest."""
    found = sorted(
        str(p.relative_to(package_dir))
        for p in Path(package_dir).rglob("*")
        if p.name in WORLD_FILES
    )
    if found:
        raise SystemExit(f"installed package carries world files: {', '.join(found)}")


if __name__ == "__main__":
    import livingproof_sim_mujoco

    module = require_inside(livingproof_sim_mujoco.__file__, sys.prefix)
    require_no_world_files(module.parent)
    print(f"installed livingproof_sim_mujoco from {module}", flush=True)

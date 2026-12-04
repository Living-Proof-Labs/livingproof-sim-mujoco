# SPDX-License-Identifier: Apache-2.0
"""Living Proof PyPI packages are internal releases for Renovate (#294).

The shared preset opens internal releases at any time with no pull request rate limit, but
only recognises them by a Living-Proof-Labs package name or source URL. livingproof-common's
PyPI page carries no source URL, so Renovate treated it as external: Monday schedule,
two concurrent and one hourly pull request, and its bump never opened while the simulator
and the robot repositories needed it.

Renovate applies matching rules in order and the last value wins, so this reads the
repository's own rules the same way and checks the settings a pep621 PyPI package gets.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# What the shared preset's last rule gives Living Proof releases.
INTERNAL = {"schedule": ["at any time"], "prHourlyLimit": 0, "prConcurrentLimit": 0}


def _rules():
    return json.loads((ROOT / "renovate.json").read_text(encoding="utf-8"))["packageRules"]


def _name_matches(patterns, name):
    for pattern in patterns:
        if pattern.startswith("/") and pattern.endswith("/"):
            if re.search(pattern[1:-1], name):
                return True
        elif pattern == name:
            return True
    return False


def _applies(rule, manager, datasource, name):
    for key, value in (("matchManagers", manager), ("matchDatasources", datasource)):
        if key in rule and value not in rule[key]:
            return False
    if "matchDepTypes" in rule:
        return False  # depType scoped rules are not package-wide
    return "matchPackageNames" in rule and _name_matches(rule["matchPackageNames"], name)


def _settings(name, manager="pep621", datasource="pypi"):
    effective = {}
    for rule in _rules():
        if _applies(rule, manager, datasource, name):
            effective.update({key: rule[key] for key in INTERNAL if key in rule})
    return effective


def test_common_bump_is_opened_at_any_time_without_a_rate_limit():
    assert _settings("livingproof-common") == INTERNAL


def test_other_living_proof_pypi_packages_are_internal_too():
    for name in ("livingproof-capability-report", "livingproof-verifier", "livingproof-sim-mujoco"):
        assert _settings(name) == INTERNAL, name


def test_external_packages_keep_the_shared_schedule_and_limits():
    for name in ("numpy", "mujoco", "pillow", "hatchling", "pytest"):
        assert _settings(name) == {}, name

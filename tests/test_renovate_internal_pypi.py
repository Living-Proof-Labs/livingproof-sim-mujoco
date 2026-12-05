# SPDX-License-Identifier: Apache-2.0
"""Guard the shared batching policy against repository-level overrides."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_use_versioned_consumer_batching_preset():
    config = json.loads((ROOT / "renovate.json").read_text(encoding="utf-8"))
    (preset,) = config["extends"]
    assert re.fullmatch(
        r"github>Living-Proof-Labs/collaboration-guidelines:renovate-batching/consumers#v\d+\.\d+\.\d+",
        preset,
    )
    assert "pep621" in config["enabledManagers"]
    scheduling = {"schedule", "groupName", "groupSlug", "updateNotScheduled"}
    assert not scheduling.intersection(config)
    assert all(not scheduling.intersection(rule) for rule in config["packageRules"])

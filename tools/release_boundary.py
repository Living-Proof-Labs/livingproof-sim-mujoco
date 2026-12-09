# SPDX-License-Identifier: Apache-2.0
"""Retain normal semantic-release handling for all unreleased commits."""

import json
import os
import subprocess
from pathlib import Path


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def classify(head="HEAD"):
    result = {
        "head": git("rev-parse", head),
        "release_needed": True,
        "reason": "Normal release handling.",
    }
    return result


if __name__ == "__main__":
    result = classify()
    print(json.dumps(result, indent=2))
    if output := os.environ.get("GITHUB_OUTPUT"):
        with Path(output).open("a") as stream:
            stream.write(f"release-needed={str(result['release_needed']).lower()}\n")
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary).open("a") as stream:
            stream.write("## Consumer release boundary\n```json\n")
            stream.write(json.dumps(result, indent=2) + "\n```\n")

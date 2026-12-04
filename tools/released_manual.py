# SPDX-License-Identifier: Apache-2.0
"""Read-only release and rendered Pages checks; never create or move tags."""

from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import subprocess
import sys


class _VisibleText(HTMLParser):
    def __init__(self):
        super().__init__()
        self._skip = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def visible_text(html):
    parser = _VisibleText()
    parser.feed(html)
    return "".join(parser.parts)


def validate_release(record, version, tag, revision, root=Path(".")):
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version) or tag != f"v{version}":
        raise ValueError("Expected a stable release version and its exact v-prefixed tag")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Expected the full verified commit")
    if (
        record.get("tag_name") != tag
        or record.get("draft") is not False
        or record.get("prerelease") is not False
        or record.get("immutable") is not True
        or not record.get("published_at")
    ):
        raise ValueError("Expected an existing published immutable stable release")
    for ref in ("HEAD", f"refs/tags/{tag}^{{commit}}"):
        actual = subprocess.check_output(["git", "rev-parse", ref], cwd=root, text=True).strip()
        if actual != revision:
            raise ValueError("Release tag and checkout must equal the verified commit")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip():
        raise ValueError("Released manual requires a clean checkout")


def validate_site(site, version, revision):
    record = json.loads((site / "provenance.json").read_text())
    if (
        record.get("version") != version
        or record.get("revision") != revision
        or record.get("channel") != "stable"
        or record.get("dirty") is not False
        or record.get("identity", {}).get("package_version") != version
    ):
        raise ValueError("Pages provenance does not match the confirmed release")
    pages = list(site.glob("*.html"))
    if not pages or not (site / "context.html").is_file():
        raise ValueError("Missing rendered manual")
    for page in pages:
        html = page.read_text()
        text = visible_text(html)
        if f"Docs: {version}" not in text:
            raise ValueError(f"Missing visible release identity: {page}")
        if revision not in html:
            raise ValueError(f"Missing source revision link: {page}")
        lowered = text.lower()
        if any(revision[:length].lower() in lowered for length in range(7, 41)):
            raise ValueError(f"Commit SHA is visible on {page}")


def main(argv, environ, root=Path(".")):
    # RELEASE_COMMIT is the commit docs-plan planned; in a catch-up run it differs from
    # the run's own GITHUB_SHA, which GitHub does not let a step override (#319).
    version, tag, revision = (environ[key] for key in ("VERSION", "RELEASE_TAG", "RELEASE_COMMIT"))
    record = json.loads((root / "artifacts/release.json").read_text())
    validate_release(record, version, tag, revision, root)
    if "--site" in argv:
        validate_site(root / "artifacts/manual/html", version, revision)


if __name__ == "__main__":
    main(sys.argv[1:], os.environ)

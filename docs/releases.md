<!-- SPDX-License-Identifier: Apache-2.0 -->
# Robot composition updates and consumer releases

G1, Go1 and Booster T1 are released-tag inputs to this repository's `robots`
dependency group, used for composition and parity tests. They are not simulator
runtime or build dependencies. The robot repositories, in contrast, depend on the
simulator at runtime. Releasing a simulator for every robot test-pin refresh can
therefore cause reciprocal release and update traffic without a runtime change.

`tools/release_boundary.py` makes a narrow local exception to the shared
maintenance-release policy. It reads every first-parent change since the nearest
reachable version tag. Only changes confined to the three robot source tags and
resolved lock source identities qualify for suppression. Source origins must
remain the expected repositories and pins must remain version tags. Dependency
requirements, package versions, transitive locks, runtime code, documentation,
workflow changes, malformed or unavailable history, and mixed changes all retain
normal semantic-release handling. Unknown classifications do not silently skip a
release. Empty history leaves semantic-release to make its normal no-op decision.

This does not disable or remove any tests, packaging checks or documentation
previews. Stable documentation follows a successful simulator release. Only the consumer release job is conditioned on the classification;
its existing verification prerequisites still apply. No existing tag or release
is rewritten. A later genuine release includes the intervening test compositions.
The exact composition remains reproducible from the merged commit's `pyproject.toml`
and `uv.lock`; its normal workflow run, test artifacts and classification job
summary identify the commit, compared release and decision, even when no consumer
tag is created. Workflow artifact retention is finite; the committed lock and
repository history remain the durable source identities.

Run the focused boundary tests with the repository's development environment:

```sh
uv run --no-sync pytest tests/test_release_boundary.py tests/test_release_workflow.py
```

The tests include a two-repository release-history fixture: a robot release
refreshes simulator test pins without creating the next simulator version, while
runtime, mixed and reverted-runtime changes still allow normal releases. This
fixture proves classification behavior, not a claim that a production Renovate
cycle has already been observed stopping.

## Released manual delivery

Verification retains its unversioned `documentation-preview`. Production Pages
is built in `deploy-docs` only after the draft finalizer succeeds. That job checks
out the returned tag and reads its release record, requiring a public, immutable,
non-prerelease release and exact equality between the tag, checkout and verified
workflow commit. Missing or mismatched release evidence fails closed.

The same manual builder receives the confirmed version through `DOCS_VERSION`;
it records the version and full source commit in provenance and renders them in
the manual. The installed-wheel help and source-bound CLI report remain part of
the build. The Pages payload is checked and uploaded under a version, commit and
attempt-specific name. Deployment retains the existing serialization and current
main check. Test-pin-only changes still verify and produce a preview without a
simulator release or stable Pages update.

If delivery fails after publication, rerun only the failed `deploy-docs` job of
that workflow run. It revalidates the same existing release and rebuilds from its
exact source; it does not call the writer or draft finalizer. Do not rerun all
jobs to retry delivery: immutable release assets cannot be replaced. A stale
revision continues to skip deployment under the existing current-main policy.

## Future PyPI delivery

`publish-pypi.yml` is a preparation receiver only. It does not use the PyPI
environment, request an OpenID Connect token, or upload anything. It accepts
only the GitHub Actions bot on protected `main` and requires the requested
immutable, stable release tag to resolve to a commit reachable from that main
revision. It queries GitHub Actions independently for a completed successful
`verify.yml` push for that exact revision on `main`; it never accepts a
caller-supplied run ID or URL. It reuses the released manual's release check
and verifies the original wheel and source distribution against GitHub's release asset digests
and the originally published `SHA256SUMS`. The embedded build provenance in
both archives must describe this exact distribution, version and commit, built
from clean tagged source with no commits after the tag. It reads metadata without
unpacking or running release code. Only the original Python files can be staged;
the Debian package, image and wheelhouse are not candidates. Staging is local to
the job and is deleted when it exits. The public dependency check does not
replace isolated wheel and source installation tests.

The current release is not PyPI-eligible. Its runtime and build still reference
Common's GitHub wheel directly, and runtime references Specs from a Git tag.
The PyPI name for Specs' subproject is `livingproof-scenario-parameters`; Git
tag `v2.3.0` packages distribution version `2.2.0`, which is not on PyPI.
Do not use the tag number as a package version, rewrite immutable assets, or
publish a placeholder. Release the genuine Specs package, migrate both
dependencies to public PyPI declarations, and verify new MuJoCo wheel and
source installs before activating delivery.

See [Collaboration Guidelines #27](https://github.com/Living-Proof-Labs/collaboration-guidelines/issues/27).
Once the PyPI organization has a publisher slot for this repository, register
`publish-pypi.yml` and the main-only `pypi` environment; use the released,
immutable shared publication action when ready. A follow-up can have the
existing trusted release assembly request this receiver on `main` using
its short-lived `GITHUB_TOKEN` and the `workflow_dispatch` event exception,
only after publication and verification of the exact release. The eventual
handoff must account for the sender's verification workflow still running
after it dispatches: wait a bounded time for GitHub to report that exact run
successful before staging, without having the sender wait on the receiver.
This is not a
manual release step or an automatic `release: published` trigger: the latter
does not start a new workflow for releases created with the built-in token.
No sender, workflow permission or existing release behavior changes here.

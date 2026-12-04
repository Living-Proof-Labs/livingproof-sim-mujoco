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
simulator release. If a prior release's Pages deploy was skipped as stale and
live docs are older than the newest release tag on main, the next main push that
publishes no release of its own (pin-only, or release-needed but no tag cut)
deploys that already published release's manual; it does not cut a new release.

If delivery fails after publication, rerun only the failed `deploy-docs` job of
that workflow run. It revalidates the same existing release and rebuilds from its
exact source; it does not call the writer or draft finalizer. Do not rerun all
jobs to retry delivery: immutable release assets cannot be replaced. A stale
revision continues to skip deployment under the existing current-main policy.

## Automatic PyPI delivery (draft rollout)

After protected-main release assembly and the required verification gate succeed,
`queue-pypi` hands the exact tag and source SHA to `publish-pypi.yml` with the
built-in token. It does not block required verification, rebuild assets, or claim
PyPI success. The shared dispatch action is pinned to immutable Guidelines v9.16.0
(`61a505a45bce05f8b2ff05416040f26d46b27d00`) in `push-attempt` mode.
The unchanged byte guard remains pinned to v9.15.0.

The bot-only protected-main receiver authenticates the supplied same-repository
`verify.yml` main-push run and its exact attempt. Both native test jobs, test
publication, release assembly and the required gate must have succeeded. Complete
job pagination is required. The sender need not have finished its remaining jobs. The receiver requires an
explicit originating `release_run_attempt` and reads that attempt endpoint, never
the latest rerun. The release publication timestamp must fall inside that exact
assembly job, with assembly beginning no more than 24 hours before preparation.
Stale releases need a separately reviewed recovery path, not an ancestry bypass.
The receiver binds the immutable stable tag to the requested source SHA reachable
from main, validates release digests, SHA256SUMS and both embedded clean tagged
provenance records, and refuses direct URL or unavailable registry dependencies.

Only the original wheel and source archive are staged. Separate clean environments
install each from public PyPI dependencies, run pip check and installed CLI help,
and verify the installed version. Original bytes are compared again and handed to
the publication job by artifact ID and computed checksums. Only that job uses the
main-only `pypi` environment and OIDC. The shared byte guard immediately precedes
the direct PyPA publisher. The sender alone has Actions write; no PAT is used.

This draft is not publication proof or publisher registration. Before merging,
confirm the exact repository / `publish-pypi.yml` / `pypi` Trusted Publisher and
finish the separately owned dependency migration (#278). Genuine stable Specs
PyPI availability remains external: no historical backfill, fake pin or metadata
rewrite is permitted. The existing Common URL and Specs Git requirement safely
refuse staging until a compatible immutable release uses registry dependencies.
Tests use benign synthetic package and registry responses, not live uploads.

See [the shared handoff guide](https://github.com/Living-Proof-Labs/collaboration-guidelines/blob/v9.16.0/docs/automatic-pypi-handoff.md).

### Attempt-bound released sender

The v9.16.0 sender transmits platform `GITHUB_RUN_ATTEMPT`. The required receiver
input has no default; its run name includes `(release_run_id:release_run_attempt)`
so deduplication recognizes only the exact originating attempt. Receiver evidence
always comes from that attempt endpoint, never the latest rerun.
Exact pending MuJoCo Trusted Publisher registration was independently confirmed.
Keep this draft until the separately owned #278 registry lock genuinely passes
and is integrated; a pending registration alone is not publication proof.

The receiver also requires a regular `publish-pypi.yml` file in the exact immutable
release source tree; a current worktree file cannot enroll a pre-enrollment release.
An aggregate failed workflow is eligible only when the exact required native,
test-publication, assembly and verification-gate jobs succeeded at the bound SHA
and attempt. This keeps an unrelated Pages failure from vetoing Python publication;
cancelled, timed-out or incomplete required evidence still refuses. Freshness and
all immutable asset checks remain mandatory.

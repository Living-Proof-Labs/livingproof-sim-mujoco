# Distribution and release

[Package release v1.0.0](https://github.com/Living-Proof-Labs/livingproof-sim-mujoco/releases/tag/v1.0.0)
is the first published release, verified on 2026-10-27. Later releases are on the
[releases page](https://github.com/Living-Proof-Labs/livingproof-sim-mujoco/releases).
This development manual and its tested candidate metadata are separate from
that package release. Historical manuals are not maintained; consult the
[source release tags](https://github.com/Living-Proof-Labs/livingproof-sim-mujoco/tags).

Python wheels, source archives, the offline wheelhouse and a versioned Docker
runtime image are release products. A Debian 12 amd64 package is optional. Wheels are pure Python wrappers but
require native MuJoCo and NumPy wheels. ARM, Windows and macOS are unverified.
The Debian package bundles locked Python dependencies, preserving their license
metadata, and depends on Python 3.12 and native libraries. The livingproof-sim
contract this package implements requires Python 3.12. Debian 12's default
Python is 3.11, so that optional package does not install there.

`task package` builds the wheel, source archive and offline wheelhouse.
`task smoke` installs the Python product and exercises real physics. After
packaging, `task smoke:debian` builds and tests a separate Debian candidate.
Install offline with `pip install --no-index --no-deps wheelhouse/*.whl` in a
Python 3.12 Linux amd64 environment. Install Debian with
`sudo apt install ./livingproof-sim-mujoco_*_amd64.deb`. Do not use sudo for Task.

The workflow reuses collaboration-guidelines v9.10.5 semantic-release to create
a draft after main verification. It assembles and tests products from that tag,
attaches all assets to the draft, and then publishes the release automatically
(`gh release edit --draft=false`), the same way capability-verifier and
livingproof-capability-report publish theirs. A release is never visible
without its required tested assets. Required assembly or Python smoke failures
keep it in draft. Debian build or smoke failures are visible warnings: the
release omits the Debian package unless that attempt verified those exact bytes.
The publisher refuses extra or changed assets in an existing draft. After a
partial upload, investigate any asset-set mismatch before retrying; do not
replace a published release.
Runtime distribution is a Docker image archive (`docker load -i runtime-amd64.tar.gz`)
attached to the release; there is no registry grant or new public package setting.

Release gates: independent PR review; hosted passing and deliberately failing
JUnit case publication; public unauthenticated downloads of all assets; two
identical clean package builds; dependency license audit; and all product tests.
Development tooling and Debian system dependencies follow the Debian repository
at build time. The headless runtime adds no system packages to its digest-pinned
base; its Python dependencies come from the locked wheelhouse. Image build
timestamps still prevent a claim of bit-for-bit image reproducibility without a
separate uncached comparison. Capture final image digest and inventories for release.

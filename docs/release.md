# Distribution and release

[Package release v1.0.0](https://github.com/Living-Proof-Labs/livingproof-sim-mujoco/releases/tag/v1.0.0)
is the first published release, verified on 2026-10-27. Later releases are on the
[releases page](https://github.com/Living-Proof-Labs/livingproof-sim-mujoco/releases).
This development manual and its tested candidate metadata are separate from
that package release. Historical manuals are not maintained; consult the
[source release tags](https://github.com/Living-Proof-Labs/livingproof-sim-mujoco/tags).

Python wheels, source archives, and the offline wheelhouse are the release
products. Wheels are pure Python wrappers but require native MuJoCo and NumPy
wheels. ARM, Windows and macOS are unverified. The livingproof-sim contract
this package implements requires Python 3.12.

`task package` builds the wheel, source archive and offline wheelhouse.
`task smoke` installs the Python product in a clean Python container and
exercises real physics. After packaging, `task smoke:debian` still builds and
smoke-tests a `.deb` candidate on Ubuntu 24.04, which ships Python 3.12 to
match the package's `python3 (>= 3.12), python3 (<< 3.13)` dependency. Debian 12
ships Python 3.11 and Debian 13 ships Python 3.13, so the candidate does not
install there. This manual does not offer that candidate as a primary release
package. Install the wheel instead, with
`pip install --no-index --no-deps wheelhouse/*.whl` in a Python 3.12 Linux
amd64 environment. Do not use sudo for Task.

The Verify workflow uses the shared Release Action to create a draft after
main verification. It assembles and tests products from that tag, then uses
the shared publisher to attach the assets and publish the release. A release is never visible
without its required tested assets. Required assembly failures keep it in draft.
Python install proof and `.deb` build or smoke failures are optional warnings.
A failed smoke does not attach a `.deb` package to the release. The candidate
remains a build of the packaging code, not an install path for Debian 12.
The publisher refuses extra or changed assets in an existing draft. After a
partial upload, investigate any asset-set mismatch before retrying; do not
replace a published release.

Release gates: independent PR review; hosted passing and deliberately failing
JUnit case publication; public unauthenticated downloads of all assets; two
identical clean package builds; dependency license audit; and all product tests.
Development tooling uses the shared pinned Living Proof development image.

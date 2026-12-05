# livingproof-sim-mujoco

**Start here: [documentation](https://docs.livingprooflabs.com/livingproof-sim-mujoco/)**

The manual follows `main`; its build context identifies the exact source revision.
[Markdown source](docs/index.md) and 14-day CI preview artifacts remain available.

A small MuJoCo-native command for loading MJCF XML / MJB models and advancing
headless physics. Original code and documentation: Apache-2.0 (see LICENSE).

```sh
livingproof-sim-mujoco --help
livingproof-sim-mujoco --model builtin:falling --steps 100 --headless
livingproof-sim-mujoco --model ./scene.xml --steps 1000 --timeout 10
livingproof-sim-mujoco --version
```

The built-in sphere falls freely under gravity: 100 steps advance 0.2 simulation
seconds and lower its z coordinate. This is engine evidence, never a robot
capability PASS. The installed CLI has no viewer, robot control, adapter or general runner.
The development environment includes a separate rendered playback example below.
Use trusted local models; native model parsing is not a security sandbox.

The wall deadline covers startup, loading and stepping. Shutdown first requests
cooperative exit, then terminates/kills the isolated worker with at most two
seconds of grace. SIGINT/SIGTERM return 130/143, timeout returns 124, invalid
input or engine errors return 2. JSON includes actual steps, simulation time,
first 16 initial/final qpos values, model dimensions, engine and build identity.
Native warnings fail execution. XML includes resolve using MuJoCo's native loader.

## Policy runner

`OnnxPolicy` runs a published ONNX locomotion policy: the policy at its control rate
(for example 50 Hz) and the joint PD inside every 500 Hz physics step. See
[docs/policy.md](docs/policy.md).

## Hallway observations

`livingproof_sim_mujoco.hallway.observe` records one hallway-walk trial as
evidence only (`livingproof-hallway-observation/2.0.0`): the base position trace,
`max_abs_lateral` and `min_base_height` with their times, `exit_time`, and every
wall contact with its start, end and depth. The walls are visual only, so a robot can
move into and through them. Wall distance is the signed `mj_geomDistance` from every
robot geom to the wall geoms (the clearance). A contact's depth is the wall intrusion:
how far the farthest robot collision geom reaches past the wall's inner face, across the
hallway. Only collision geometry counts (contype/conaffinity nonzero, an explicit contact
pair, or the same geom group as those, which is how the G1 and Go1 mark their collision
class); visual-only meshes never do. A geom counts for a wall only while it is alongside it (within the
wall's x and z span, or overlapping it at its end), so a part past the wall's end is not in
the wall. A body with no collision geom at all (the G1's
shoulders, torso and pelvis, for example) falls back to its visual geoms so it is still
measured; such bodies are listed in `wall_intrusion.geometry.visual_fallback_bodies` (and
`bodies_without_collision_geoms`), summarized in the evidence `manifest.json` under
`wall_intrusion`, and logged once per run at INFO level; a robot with no
collision geom at all is refused.
The trial ends `left_hallway` (with `left_hallway.via` naming the wall, or
`exit-outside-segment`) as soon as any robot collision geom reaches past a wall's outer face, or
when the base reaches the exit line with |y| above the half-width; only a crossing within
the exit segment ends `crossed_exit`. Format 2.0.0 replaced 1.0.0's depth (a penetration
distance that peaks and falls as a body passes through a thin wall) and added the
`wall_intrusion` trace column, `left_hallway` and `wall_intrusion` fields. It applies no
thresholds and decides no outcome. The capability verifier's evaluators do that.

## Evidence media

`python -m livingproof_sim_mujoco.media` re-runs an evidence trial and writes MCAP
recordings and mp4 screencasts. Install the `media` extra. On Linux, importing
`livingproof_sim_mujoco.media` sets `MUJOCO_GL` to `osmesa` when `DISPLAY` is unset
or empty and `MUJOCO_GL` is not already set, so a headless machine can render
without a window. A value already in the environment is left unchanged. macOS,
Windows, and a Linux session that has `DISPLAY` set do not receive this default.
See [Evidence media](docs/evidence.md) for the command.

## Development

Docker and Task 3.54.0 are host prerequisites. `task setup`, `task verify`,
`task package`, and `task smoke` retain the repository Docker workflow.
Inside the devcontainer, ordinary `task setup`, `task check`, `task test`, and
`task verify` use the prepared tooling directly, without Docker. Bare `task`
shows help successfully. `task image` and `task smoke` remain Docker-host tasks;
`task package` can build products inside the prepared container.

### Try it in browser-based VS Code / Codespaces

Use a Linux amd64 Codespace; simulation and rendering run remotely, so your
local ARM laptop only needs a browser. No ARM product support is claimed.
After opening this branch in a devcontainer, wait for creation setup to finish:

```sh
task
task test
task preview
```

In VS Code's **Ports** tab, find port **8000** (add it if absent), confirm its
visibility is **Private**, and select **Open in Browser**. Use the forwarded
HTTPS URL supplied by Codespaces while signed into the same GitHub account;
your laptop's `localhost:8000` is not the remote service. No public port is needed.
The page shows actual MuJoCo-rendered frames of the built-in sphere falling,
with Play/Pause and a frame slider. This is **recorded playback**, slowed to
one tenth speed, not live interactive simulation, a robot demo, or a desktop
MuJoCo viewer. It records 200 steps / 0.4 simulation seconds; the model has no floor.
Ctrl+C stops serving. Re-run `task preview` to regenerate the frames.

Run `task render` to generate the same 41 PNG frames, `trajectory.json`
(including engine identity and recorded positions), and `index.html` under
`artifacts/preview` without starting a server. CI retains these for 14 days
in the artifact `mujoco-evidence-amd64-<run attempt>`. The attempt number is
part of the name, so each run attempt keeps its own files. The HTML playback
requires a local HTTP server; individual PNGs and the JSON can be inspected
directly.

For JSON physics output:

```sh
uv run --no-sync livingproof-sim-mujoco --model builtin:falling --steps 100 --headless
```

For an existing container built before this change, the immediate command
workaround is `task -t Taskfile.runtime.yml setup`, then
`task -t Taskfile.runtime.yml test`. To use the new ordinary task routing and
CPU graphics library, run **Codespaces: Rebuild Container** after checking out
this branch. Setup needs no sudo. If setup fails, inspect the creation log,
resolve the reported error and rerun `task setup`.

`task preview` serves only generated assets on container loopback port 8000;
it does not serve the checkout. If that port is occupied, stop the other server
or run `uv run --no-sync python tools/preview.py --port 8001` and forward 8001
privately instead. `task test:preview` installs pinned Chromium and tests real
rendering, HTTP isolation and playback controls. `task docs` builds the manual;
`task docs:reference` refreshes generated references.

See [development and verification](docs/verification.md) for tested scope and
[GitHub's port-forwarding guide](https://docs.github.com/en/codespaces/developing-in-a-codespace/forwarding-ports-in-your-codespace)
for private browser access. No hosted Codespace or its authentication flow has
been exercised by these local container tests.

Dependencies are declared with `>=` floors and hash-locked in uv.lock, which holds the tested versions (MuJoCo 3.17.0). numpy is a range (`>=2.4.6,<3`) so robot repositories that pin their own numpy can resolve against any simulator release; the lock holds one tested version.
The engine wheel bundles the native engine. Shared identity uses the released
[livingproof-common](https://pypi.org/project/livingproof-common/) (`pyproject.toml` declares a `>=` floor; uv.lock holds the tested version). Scenario resolution uses
[livingproof-scenario-parameters 3.3.0](https://pypi.org/project/livingproof-scenario-parameters/3.3.0/).
See docs/evidence.md for actual tested platforms and remaining release gates.

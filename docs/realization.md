# World realization

World specs are neutral and live in
[livingproof-worlds](https://github.com/Living-Proof-Labs/livingproof-worlds). This package
holds no world spec, schema or pin. It keeps only the MuJoCo **realization**: how a spec is
translated into MJCF, and the MuJoCo-only settings for each spec it can build.

## The caller passes the spec

The caller (the verifier) resolves a world from livingproof-worlds, validates it against the
published schema and passes the parsed `world.json` with its sha256, world id and content
version:

```python
from livingproof_sim_mujoco import realization

xml = realization.to_mjcf(world, world_id="hallway-open", world_version="0.1.0", sha256=digest)
model = realization.compile_model(xml)
```

`livingproof_sim_mujoco.realization` never opens a world file and downloads nothing. The
compiled model records the spec it was built from as the custom text `livingproof:world`
(`<id> <version> sha256:<digest>`). That digest is the caller's claim: only its shape is checked
(a `sha256` that is not 64 lowercase hex characters is a `ValueError`). This package does not
hash the document or verify the digest; integrity checking belongs to the caller.

`MujocoSimulator.setup` builds that same MJCF. When the caller supplies a robot model, the
simulator attaches the caller's MJCF at the world origin and checks that the named base body,
keyframe, actuators and sensors are in the compiled model. Without a setup `start` it does not
move the base: a keyframe in the caller's model is applied as stored. With `start`, the name of
a pose place, each run moves the base to that place's x, y and yaw. See
[Use as a simulator](simulator.md).

## How a realization declares its spec

Each realization is `src/livingproof_sim_mujoco/realizations/<world_id>-<world_version>.mujoco.json`
and declares the spec it builds:

| Key | Meaning |
| --- | --- |
| `world_id` | The world spec id, for example `hallway-open`. |
| `world_version` | The spec's `content_version`, for example `0.1.0`. |
| `world_format` | The `world.json` format string it supports, for example `livingproof-world/0.1`. |

Translation refuses, before building any model:

- a spec whose `id` or `content_version` is not the id and version the caller named;
- a spec whose id, version or format is not the realization's. The `MISMATCH` error names
  the expected and the received id, version and format;
- a world id and version with no realization: `UNSUPPORTED: <world> <version>: no MuJoCo realization`.

A `livingproof-world/0.4` spec whose id and version have no shipped
realization file is not refused: `resolve_realization` builds it through the generic default
realization (`default_realization`, the canonical pinned MuJoCo settings). A shipped
realization file always wins for the world it declares. This covers every valid 0.4 world,
including Phase A (`hallway-open` 0.3.0-0.8.0) and Phase B (`stairs-straight`,
`ramp-ada`, `ramp-industrial`, `floor-uneven` 0.1.0) from livingproof-worlds 2.5.0,
without a per-version file. The 0.4 format checks still apply, so an invalid 0.4 spec is
UNSUPPORTED. A spec in formats 0.1-0.3 with no shipped realization stays UNSUPPORTED.

Realizations today: `hallway-open` 0.1.0, 0.2.0, and 0.9.0 (`livingproof-world/0.1`),
`hallway-corner` 0.1.0 (`livingproof-world/0.2`), and `hallway-corner` 0.2.0, 0.3.0, and 0.4.0
(`livingproof-world/0.3`).

## What is translated

`world.json` box geometry is copied verbatim into MJCF geoms. Named places become sites:
segments as a reference site plus `name/0` and `name/1`, polylines as `name/i`, a region as a
flat box site, and poses as sites whose quaternion encodes the yaw. Formats `livingproof-world/0.1`, `0.2` and `0.3` map the same way; a 0.3 `traversals`
list must name existing places.

Format `livingproof-world/0.4` adds terrain and hazard geometry roles (`threshold`,
`coaming`, `obstacle`, `step`, pitched `ramp` boxes with `axis`/`pitch_deg`, and
stepped `ramp` staircases with `axis`/`steps`/`uphill`) and optional `z` elevation on
`region` places. Pitched ramps are translated into rotated MuJoCo box geoms matching
`livingproof-world/0.4` corner coordinates; stepped ramps expand into `<name>-step-<k>`
box geoms whose contacts map back to the declared world geometry `<name>` in
`values["contacts"]`, keeping obstacle, coaming, threshold, step, and ramp contacts
separate from `wall` contacts. Use `realization.default_realization(...)` for the canonical
pinned MuJoCo settings on `livingproof-world/0.4` worlds.

Floor geoms are opaque and wall geoms translucent (alpha 0.45), so the trial screencast shows
the robot through a wall. Colour is visual only and never changes collisions.

A world may declare `boundaries` (such as hallway-open 0.2.0/0.9.0, hallway-corner 0.3.0/0.4.0,
and `livingproof-world/0.4` worlds): the closed region a runner ends a trial at, as floor-plane
`vertices` and one named `edges` entry per vertex, each a `wall`, `floor-edge`, or (in world
contract 0.6.0) `finish-line`. The simulator never ends a trial, so `boundaries` builds nothing; the
walls and open floor ends it names are the geometry built from `geometry`. A malformed `boundaries`
is UNSUPPORTED.

Any declared feature without a mapping (another format, a non-box geometry, an unknown role,
place type or field, units other than `m`, a malformed or non-finite number, a wrong point
count, a repeated name) raises `UNSUPPORTED: <world> <version>: <feature>`. Nothing is
substituted.

## MuJoCo-only settings

A realization may hold only these keys; any other key is UNSUPPORTED. They never change
geometry or places.

| Section | Keys |
| --- | --- |
| `option` | `timestep`, `integrator`, `gravity`, `cone` |
| `contact` | `solref`, `solimp`, `friction`, `condim`, `margin` (must be 0: a margin moves the collision boundary) |
| `probe` | `radius`, `density`, `friction`, `drive`, `kv`, `force_limit`, `max_speed` |

Some values are pinned, because the collision checks and the probe are defined with them. A
realization that differs raises `UNSUPPORTED: <world> <version>: extension <key> = <value>
contradicts the pinned <value>`:

| Key | Pinned value |
| --- | --- |
| `option.gravity` | `[0.0, 0.0, -9.81]` |
| `option.timestep` | `0.002` s (500 Hz) |
| `probe.radius` | `0.1` m |
| `probe.density` | `1000.0` kg/m³ |
| `probe.friction[0]` | `0.1` |
| `probe.max_speed` | `0.25` m/s |

The probe start height, `START_Z`, is 0.75 m. Tests assert each literal value on every
realization.

`to_mjcf(..., probe=True)` adds a sphere on x, y and z slide joints, starting 0.75 m above
the origin, with velocity servos on x and y. The tests use it to check that the floor and
walls collide where the spec says, and that `mj_resetData` restores the geometry, places
and probe start. No result document is produced; run results belong to the verifier and
grading to evaluators.

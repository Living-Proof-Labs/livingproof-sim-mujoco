# Use as a simulator

This package implements the [livingproof-sim](https://github.com/Living-Proof-Labs/livingproof-sim)
simulator contract (`livingproof-sim>=3.1.0`) and registers `mujoco` under the
`livingproof.sims` entry-point group. A runner loads it by name and does not import
this package:

```python
from livingproof_sim import load_sim

sim = load_sim("mujoco")
sim.setup(config)
observations = sim.run_with_robot(trial, robot)
sim.stop()
```

`MujocoSimulator` has `setup`, `run`, `stop`, and `run_with_robot`. `run` is the
open-loop path and calls no robot.

## Setup

`setup(config)` requires the contract keys `trial`, `world` and `robot`, and accepts the
optional `robot_model`, `start` (see [Start place](#start-place)) and `media_dir` (see
[Screencast](#screencast)). It builds from `world`, `robot_model`, `start` and `media_dir`.
`trial` and `robot` are checked but not otherwise used.

Before it builds anything, `setup` checks the config with livingproof-sim's
`validate_setup`: `trial`, `world` and `robot` are required (`robot` may be `null`), an
unknown key is refused, and `robot_model`, when given, must have every key of
livingproof-robot's robot model schema and no other. A failure raises livingproof-sim's
`ContractValidationError` (a `ValueError`) whose `key` is the dotted path, for example
`robot_model.keyframe`, and leaves the simulator as it was.

A config that passes that check but fails this package's own checks, for example an
actuator name that is not in the MJCF, raises before anything is stored. The world, model
and robot model from the previous successful setup stay in place.

`world` is the caller's world spec. This package does not fetch or substitute a world.
The value is a mapping:

| Field | Meaning |
| --- | --- |
| `spec` | The parsed `world.json`. |
| `sha256` | SHA-256 of the file bytes the caller parsed. The realization records it and checks only its shape. |
| `id`, `version` | Optional names the caller used. When present they must match `spec`. An id and version alone are refused. |

The spec is built with the declared MuJoCo realization. A spec that realization does
not support is refused before a model is compiled.

`robot_model` is the contract's model description: `format` (`mjcf`), `path`, `sha256`,
`base_body`, `keyframe` (a name, or `null` for the model's default state), `actuators`,
`sensors`, and `control_dt_s`, all required. The file
bytes must match `sha256`. This package does not know robot makers. The model is MJCF
XML. A binary MJB model is refused, because the installed MuJoCo cannot turn an MJB
back into a spec to attach to the realized world.

With no `robot_model`, setup builds the world with the realization's probe sphere.
`run` steps that sphere.

`control_dt_s` defaults to the contract's 0.02 seconds and must be a positive multiple
of the realized timestep (0.002 seconds for the realizations shipped today).

## Start place

`start` names a pose place of the world (`type` `"pose"`, with `position` and `yaw_deg`), for
example the `places.start` of the scenario being run. Every `run` and `run_with_robot` begins with
the base at that place's x and y, turned by its `yaw_deg`. The model's own state is kept: its
`keyframe` joint pose and the base height, so the place's z is not used. Without `start` the
base begins where the model puts it, at the world origin for a model written around it.

A `start` the simulator cannot apply raises livingproof-sim's `ContractValidationError` with `key`
`start`, before anything is stored: a name the world has no pose place for, or a robot whose
`base_body` has no joint of its own that is free, since only a free base can be moved to a place.
Without a robot the probe sphere slides to the place's x and y, and its yaw is not applied.

## Run

`run(trial)` and `run_with_robot(trial, robot)` both step `trial["steps"]` control
periods (the contract default is 3). Each period is an integer number of physics steps.

`run_with_robot` calls `robot.control(sensors, command)` once per period. `sensors` is
a copy of the previous observation's `values`. `command` is a copy of `trial["command"]`,
or `{}` when the trial has none. The returned actuator targets apply to the next period.
An empty mapping keeps the previous targets. The setup `robot_model` wins over
`robot.model().to_config()`. When setup had none, each `run_with_robot` call checks the
robot's own model and installs it unless that same model is already installed, so a later
call with a different robot runs that robot's model.
That model gets the same livingproof-sim robot model schema check as setup's
`robot_model`: a missing or unknown key raises `ContractValidationError` with the same
`key` (for example `robot_model.keyframe`) before anything is spawned or `control` is
called. If `to_config()` returns something other than a mapping (for example a list, a
string or `None`), `run_with_robot` raises `ContractValidationError` with `key`
`robot_model`, also before anything is spawned. If `model()` or `to_config()` itself
raises, the error is wrapped in a `TypeError` (the original is its `__cause__`).

Both run methods check the trial with livingproof-sim's `validate_trial` before the first
step: an unknown key, a negative `steps` or a `command` that is not a mapping raises
`ContractValidationError` and no `control` call is made.

Every mapping `control` returns is checked with livingproof-sim's `validate_targets` against
the model's `actuators` before it is applied: a name the model does not have, a value that
is not a number, a non-finite number or an integer too large for a float raises
`ContractValidationError` whose `key` is the actuator name.

Before `setup`, and after `stop`, both run methods raise `RuntimeError`.

## Screencast

With `media_dir` in the setup config, each `run` and `run_with_robot` also records a
screencast of the trial into that directory. livingproof-verifier passes one by default
(`--no-media` turns that off) and records the video in the run. Without `media_dir`
nothing is rendered or written.

- The file is `<media_dir>/<trial name>.webm`: WebM with VP9 video, 640×480, which
  browsers play inline. Without a `name` the file is `trial.webm`. A trial name is never
  refused: a name that is not a plain file name (letters, digits, `.`, `_` and `-`,
  starting with a letter or digit) is cleaned up, with each run of other characters
  becoming `-`, and the first 8 hex digits of the name's SHA-256 are appended, so
  `walk hallway` gives `walk-hallway-<hash>.webm`. The file is always inside `media_dir`.
- Frames are taken at most 25 times per simulation second, at the end of a control
  period, and each is stamped with its simulation time, so the video plays at
  simulation speed. A tracking camera follows `base_body` (or the probe).
- Rendering uses a scratch copy of the simulation state, so the observations are the
  same with or without a screencast.
- When the trial completes, the last observation's `values` gain `media`: a list with
  one entry `{"role": "video", "path", "media_type": "video/webm", "codec": "vp9",
  "sha256", "bytes", "width", "height", "frames", "duration_s"}`. `path` is relative to
  `media_dir`, and `sha256` is the digest of the finished file. The verifier records
  the observations in the run evidence, so a report can find and check the video there.
- When the runner ends a trial early with `EndTrial`, the video is finished the same way
  and its reference goes on the last observation returned, the one the ending call received.
- When a trial fails with an error, the frames recorded so far are kept in the file, but
  no observation is returned to carry the reference.

Encoding needs PyAV, which is in the optional `media` extra:
`pip install "livingproof-sim-mujoco[media]"`. If `media_dir` is set and PyAV is not
installed, `setup` raises `RuntimeError` naming that extra and how to turn media off
(`livingproof-verifier --no-media`, which leaves `media_dir` out). `setup` also refuses a
`media_dir` that is not an existing directory. Offscreen rendering needs a headless GL:
`MUJOCO_GL=osmesa`, as the livingproof image sets, or `MUJOCO_GL=egl`.

## Observations

Each result is a `SimulationObservation` with `step`, `time_s`, and `values`:

| Key | Meaning |
| --- | --- |
| `sensors` | Sensor name to a list of floats, for the names in `robot_model`. |
| `joints` | Joint name to `position` and `velocity`. A one-degree joint is a number; a free or ball joint is the list of its coordinates. |
| `base_pose` | `position` `[x, y, z]` and `quaternion` `[w, x, y, z]` of `base_body` (or the probe) in the world spec frame. The realization copies the spec's coordinates into the MuJoCo world, and the robot is attached at the origin of that frame. |
| `contacts` | `geom_a`, `geom_b`, and `depth` for each contact between a world geom and the robot or probe. Names are in alphabetical order. `depth` is the penetration, the negation of MuJoCo's contact distance. |

The keys carry no hallway, route, or grading terms. A contact's geom name may still be
a name from the world spec, such as a wall. When attaching a robot MJCF, every robot
geom whose `contype` and `conaffinity` are both `0` is enabled for collision with
world geoms (walls and floor) without turning on robot self-collision.

## Ending a trial early

Ending a trial early is the runner's decision, carried by `EndTrial` from
`robot.control` (livingproof-sim's "Ending a trial early"). The simulator makes no further
`control` calls, finishes the screencast and returns the observations recorded so far: step 0
up to the one the ending call received. It never raises `EndTrial`. It does not end a trial
because of a contact, a place, a fall, or any other scenario condition. The planned
periods run unless `control` raises, or a physics step reports a non-finite
`qpos`, `qvel` or `qacc`, or MuJoCo increments `BADQPOS`, `BADQVEL` or `BADQACC`.
That failure is a `RuntimeError` naming the control period, the time and the
warning. The loop does not continue from the state MuJoCo resets after that
warning. A non-finite actuator target (`NaN` or infinity) is refused before it
is applied (see [Run](#run)).

`stop()` releases the model and data. Calling it again does nothing.

## What stays where it was

The headless command's worker-process deadline is unchanged. These contract methods
run in the caller's process; the runner owns that process.

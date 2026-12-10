# Use as a simulator

This package implements the [livingproof-sim](https://github.com/Living-Proof-Labs/livingproof-sim)
simulator contract (`livingproof-sim>=1.5.0`) and registers `mujoco` under the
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

`setup(config)` reads the contract keys `world` and `robot_model`.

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
`base_body`, optional `keyframe`, `actuators`, `sensors`, and `control_dt_s`. The file
bytes must match `sha256`. This package does not know robot makers. The model is MJCF
XML. A binary MJB model is refused, because the installed MuJoCo cannot turn an MJB
back into a spec to attach to the realized world.

With no `robot_model`, setup builds the world with the realization's probe sphere.
`run` steps that sphere.

`control_dt_s` defaults to the contract's 0.02 seconds and must be a positive multiple
of the realized timestep (0.002 seconds for the realizations shipped today).

## Run

`run(trial)` and `run_with_robot(trial, robot)` both step `trial["steps"]` control
periods (the contract default is 3). Each period is an integer number of physics steps.

`run_with_robot` calls `robot.control(sensors, command)` once per period. `sensors` is
a copy of the previous observation's `values`. `command` is a copy of `trial["command"]`,
or `{}` when the trial has none. The returned actuator targets apply to the next period.
An empty mapping keeps the previous targets. The setup `robot_model` wins over
`robot.model().to_config()`; the robot's own model is used only when setup had none.

Before `setup`, and after `stop`, both run methods raise `RuntimeError`.

## Observations

Each result is a `SimulationObservation` with `step`, `time_s`, and `values`:

| Key | Meaning |
| --- | --- |
| `sensors` | Sensor name to a list of floats, for the names in `robot_model`. |
| `joints` | Joint name to `position` and `velocity`. A one-degree joint is a number; a free or ball joint is the list of its coordinates. |
| `base_pose` | `position` `[x, y, z]` and `quaternion` `[w, x, y, z]` of `base_body` (or the probe) in the world spec frame. The realization copies the spec's coordinates into the MuJoCo world, and the robot is attached at the origin of that frame. |
| `contacts` | `geom_a`, `geom_b`, and `depth` for each contact between a world geom and the robot or probe. Names are in alphabetical order. `depth` is the penetration, the negation of MuJoCo's contact distance. |

The keys carry no hallway, route, or grading terms. A contact's geom name may still be
a name from the world spec, such as a wall.

## Stop

Stopping early is the evaluator's decision, carried by `StopRequested` from
`robot.control`. The simulator lets that exception propagate unchanged and makes no
further `control` calls. It never raises `StopRequested`. It does not end a trial
because of a contact, a place, a fall, or any other scenario condition. The planned
periods run unless `control` raises, or a physics step reports a non-finite
`qpos`, `qvel` or `qacc`, or MuJoCo increments `BADQPOS`, `BADQVEL` or `BADQACC`.
That failure is a `RuntimeError` naming the control period, the time and the
warning. The loop does not continue from the state MuJoCo resets after that
warning. A non-finite actuator target (`NaN` or infinity) is refused before it
is applied.

`stop()` releases the model and data. Calling it again does nothing.

## What stays where it was

Importing the package pins the CPU dispatch in `cpu.py` before a policy library can
load, so repeated runs on one machine match. The headless command's worker-process
deadline is unchanged. These contract methods run in the caller's process; the runner
owns that process.

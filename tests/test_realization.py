# SPDX-License-Identifier: Apache-2.0
"""A caller's world spec builds in MuJoCo through its declared realization (#381).

The spec comes from ``tests/fixtures/worlds`` (copied from livingproof-worlds), never
from the package. The geometry, place, gravity, collision and reset checks are plain
assertions on the compiled model; nothing writes a result document.
"""

import copy
import io
import json
import math
from pathlib import Path

import mujoco
import pytest
from world_fixtures import PROVENANCE, declared, spec

from livingproof_sim_mujoco import realization

OPEN = "hallway-open/0.1.0/world.json"
SRC = Path(realization.__file__).resolve().parent
TOL = 0.01


@pytest.fixture(scope="module")
def world():
    return spec(OPEN)


def mjcf(world, **kwargs):
    doc, digest = world
    return realization.to_mjcf(doc, **declared(doc, digest), **kwargs)


def test_hallway_open_fixture_is_from_the_latest_worlds_release():
    entry = PROVENANCE["files"][OPEN]
    assert PROVENANCE["repository"] == "Living-Proof-Labs/livingproof-worlds"
    assert entry["tag"] == "v1.5.2"
    assert entry["commit"] == "64eb4aef094fc71836f3d6895cd106ba2b2c4075"


def test_model_builds_from_a_tests_fixture_spec_and_reads_nothing_else_under_src(
    world, monkeypatch
):
    """Only the realization file is read from the package; the spec is the caller's."""
    opened = []
    real_open = io.open

    def spy(file, *args, **kwargs):
        opened.append(Path(file).resolve())
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", spy)
    xml = mjcf(world)
    monkeypatch.setattr(io, "open", real_open)
    under_src = [p for p in opened if p.is_relative_to(SRC)]
    assert under_src, "the realization is read from the package"
    assert all(p.parent == SRC / "realizations" for p in under_src), under_src
    assert all(p.name.endswith(".mujoco.json") for p in under_src), under_src
    model = realization.compile_model(xml)
    assert model.ngeom == 3


def test_model_records_the_callers_world_id_version_and_sha256(world):
    doc, digest = world
    model = realization.compile_model(mjcf(world))
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, "livingproof:world")
    assert i >= 0
    adr, size = model.text_adr[i], model.text_size[i]
    data = bytes(model.text_data[adr : adr + size - 1]).decode()
    assert data == f"hallway-open 0.1.0 sha256:{digest}"


@pytest.mark.parametrize("bad", ["", "D60BB8" + "0" * 58, "ab" * 20, None])
def test_sha256_must_be_a_hex_digest(world, bad):
    doc, _ = world
    with pytest.raises(ValueError, match="sha256"):
        realization.to_mjcf(doc, world_id="hallway-open", world_version="0.1.0", sha256=bad)


@pytest.mark.parametrize(
    "name",
    [
        "hallway-open/0.1.0/world.json",
        "hallway-corner/0.1.0/world.json",
        "hallway-corner/0.2.0/world.json",
        "hallway-open/0.2.0/world.json",
        "hallway-corner/0.3.0/world.json",
        "hallway-corner/0.4.0/world.json",
        "hallway-open/0.9.0/world.json",
    ],
)
def test_every_realization_builds_the_spec_it_declares(name):
    doc, digest = spec(name)
    found = realization.load_realization(doc["id"], doc["content_version"])
    assert (found["world_id"], found["world_version"], found["world_format"]) == (
        doc["id"],
        doc["content_version"],
        doc["format"],
    )
    model = realization.compile_model(realization.to_mjcf(doc, **declared(doc, digest)))
    assert model.ngeom == len(doc["geometry"])


@pytest.mark.parametrize(
    "world_id,version", [("hallway-closed", "0.1.0"), ("hallway-open", "0.99.0")]
)
def test_a_spec_with_no_realization_is_unsupported_not_substituted(world_id, version):
    with pytest.raises(realization.Unsupported, match="no MuJoCo realization") as info:
        realization.load_realization(world_id, version)
    assert str(info.value).startswith(f"UNSUPPORTED: {world_id} {version}: ")


def _ident(world_id, version, fmt):
    return f"id {world_id!r} version {version!r} format {fmt!r}"


def test_spec_other_than_the_one_the_caller_named_is_refused(world):
    corner, digest = spec("hallway-corner/0.1.0/world.json")
    with pytest.raises(realization.Mismatch) as info:
        realization.to_mjcf(corner, world_id="hallway-open", world_version="0.1.0", sha256=digest)
    message = str(info.value)
    assert _ident("hallway-open", "0.1.0", "livingproof-world/0.2") in message
    assert _ident("hallway-corner", "0.1.0", "livingproof-world/0.2") in message


@pytest.mark.parametrize(
    "edit, realization_name, expected, received",
    [
        pytest.param(
            lambda w: w.update(format="livingproof-world/0.2"),
            None,
            ("hallway-open", "0.1.0", "livingproof-world/0.1"),
            ("hallway-open", "0.1.0", "livingproof-world/0.2"),
            id="format",
        ),
        pytest.param(
            lambda w: w.update(content_version="0.2.0"),
            "hallway-open-0.1.0",
            ("hallway-open", "0.1.0", "livingproof-world/0.1"),
            ("hallway-open", "0.2.0", "livingproof-world/0.1"),
            id="version",
        ),
        pytest.param(
            lambda w: w.update(id="hallway-other"),
            "hallway-open-0.1.0",
            ("hallway-open", "0.1.0", "livingproof-world/0.1"),
            ("hallway-other", "0.1.0", "livingproof-world/0.1"),
            id="id",
        ),
    ],
)
def test_realization_mismatch_is_refused_up_front_naming_expected_and_received(
    world, monkeypatch, edit, realization_name, expected, received
):
    doc = copy.deepcopy(world[0])
    edit(doc)
    given = None
    if realization_name:
        given = json.loads((SRC / "realizations" / f"{realization_name}.mujoco.json").read_text())

    def never(*_args, **_kwargs):
        raise AssertionError("translation went past the realization check")

    monkeypatch.setattr(realization, "supported", never)
    monkeypatch.setattr(realization, "check_extension", never)
    with pytest.raises(realization.Mismatch) as info:
        realization.to_mjcf(
            doc,
            world_id=doc["id"],
            world_version=doc["content_version"],
            sha256=world[1],
            realization=given,
        )
    message = str(info.value)
    assert message.startswith("MISMATCH: the realization builds")
    assert _ident(*expected) in message and _ident(*received) in message


def test_extension_holds_no_geometry_or_places():
    for path in (SRC / "realizations").glob("*.mujoco.json"):
        assert not {"geometry", "places", "dimensions"} & set(json.loads(path.read_text())), path


def test_mjcf_compiles_with_geometry_verbatim_and_places_as_sites(world):
    doc, _ = world
    model = realization.compile_model(mjcf(world))
    for g in doc["geometry"]:
        i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g["name"])
        assert list(model.geom_pos[i]) == pytest.approx(g["centre"], abs=TOL)
        assert list(2 * model.geom_size[i]) == pytest.approx(g["size"], abs=TOL)
        assert list(model.geom_quat[i]) == pytest.approx([1, 0, 0, 0])  # axis-aligned
    sites = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, i) for i in range(model.nsite)}
    assert {p["name"] for p in doc["places"] if p["type"] != "polyline"} <= sites
    assert {"passage-centreline/0", "passage-centreline/1", "entrance/0", "exit/1"} <= sites
    assert model.ngeom == 3  # no robot, no probe in the world model


def test_walls_are_translucent_and_the_floor_opaque_so_the_screencast_shows_the_robot(world):
    doc, _ = world
    model = realization.compile_model(mjcf(world))
    roles = {g["name"]: g["role"] for g in doc["geometry"]}
    assert "wall" in roles.values()
    for name, role in roles.items():
        alpha = model.geom_rgba[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)][3]
        if role == "wall":
            assert 0 < alpha < 1, (name, alpha)
        else:
            assert alpha == 1, (name, alpha)


def test_places_and_yaws_read_back_as_the_spec_says(world):
    doc, _ = world
    model = realization.compile_model(mjcf(world))

    def site(name):
        return model.site(name)

    for p in doc["places"]:
        n, t = p["name"], p["type"]
        if t == "pose":
            assert list(site(n).pos) == pytest.approx(p["position"], abs=TOL)
            w, _, _, z = site(n).quat
            yaw = math.degrees(2 * math.atan2(z, w))
            assert (yaw - p["yaw_deg"] + 180) % 360 - 180 == pytest.approx(0, abs=0.5)
        elif t == "segment":
            assert list(site(n).pos) == pytest.approx(p["reference"], abs=TOL)
            for i, pt in enumerate(p["points"]):
                assert list(site(f"{n}/{i}").pos) == pytest.approx(pt, abs=TOL)
        elif t == "polyline":
            for i, pt in enumerate(p["points"]):
                assert list(site(f"{n}/{i}").pos) == pytest.approx(pt, abs=TOL)
        elif t == "region":
            s = site(n)
            for axis, i in (("x", 0), ("y", 1)):
                assert s.pos[i] - s.size[i] == pytest.approx(p[axis][0], abs=TOL)
                assert s.pos[i] + s.size[i] == pytest.approx(p[axis][1], abs=TOL)


@pytest.mark.parametrize(
    "edit,feature",
    [
        (
            lambda w: w.update(format="livingproof-world/0.5"),
            "world format 'livingproof-world/0.5'",
        ),
        (lambda w: w.update(lights=[]), "top-level field 'lights'"),
        (lambda w: w["geometry"][1].update(type="mesh"), "geometry 'wall-left' type 'mesh'"),
        (
            lambda w: w["geometry"][2].update(rotation=[0, 0, 5]),
            "geometry 'wall-right' field 'rotation'",
        ),
        (lambda w: w["geometry"][0].update(role="ceiling"), "geometry 'floor' role 'ceiling'"),
        (
            lambda w: w["places"].append({"name": "door", "type": "door"}),
            "place 'door' type 'door'",
        ),
        (lambda w: w["places"][4].update(pitch_deg=5), "place 'spawn-entrance' field 'pitch_deg'"),
        (lambda w: w.update(units="ft"), "units 'ft'"),
    ],
)
def test_unmapped_feature_is_unsupported_naming_world_version_feature(world, edit, feature):
    doc = copy.deepcopy(world[0])
    edit(doc)
    given = json.loads((SRC / "realizations" / "hallway-open-0.1.0.mujoco.json").read_text())
    given["world_format"] = doc["format"]  # reach the feature check for an unknown format too
    with pytest.raises(realization.Unsupported) as info:
        realization.to_mjcf(doc, **declared(doc, world[1]), realization=given)
    assert str(info.value) == f"UNSUPPORTED: hallway-open 0.1.0: {feature}"


def _realization():
    return json.loads((SRC / "realizations" / "hallway-open-0.1.0.mujoco.json").read_text())


@pytest.mark.parametrize(
    "edit, feature",
    [
        (lambda e: e.__setitem__("ccd", {}), "extension key 'ccd'"),
        (lambda e: e.__setitem__("fixture", "hallway-open"), "extension key 'fixture'"),
        (lambda e: e["contact"].__setitem__("gap", 0.0), "extension key 'contact.gap'"),
        (lambda e: e["probe"].__setitem__("roll", True), "extension key 'probe.roll'"),
    ],
)
def test_unknown_realization_key_is_unsupported(world, edit, feature):
    given = _realization()
    edit(given)
    with pytest.raises(realization.Unsupported) as info:
        mjcf(world, realization=given)
    assert info.value.feature == feature
    assert info.value.world_id == "hallway-open"  # not the old `fixture` name
    assert not hasattr(info.value, "fixture")


def test_nonzero_contact_margin_is_unsupported(world):
    given = _realization()
    given["contact"]["margin"] = 0.005
    with pytest.raises(realization.Unsupported) as info:
        mjcf(world, realization=given)
    assert info.value.feature.startswith("extension contact.margin 0.005")


# Physics checks with the realization's probe sphere: plain assertions, no result document.


@pytest.fixture(scope="module")
def probe_model(world):
    model = realization.compile_model(mjcf(world, probe=True))
    return model, mujoco.MjData(model)


def _ids(model):
    joints = {
        a: model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"probe-{a}")]
        for a in "xyz"
    }
    return joints, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "probe")


def _drive(model, data, target, axis, seconds, speed):
    """Velocity-servo drive on one axis; returns (x, y, bottom z, |v_axis|, contacts) per step."""
    joints, probe = _ids(model)
    act = model.actuator(f"drive-{axis}").id
    radius = float(model.geom_size[probe][0])
    out = []
    for _ in range(int(round(seconds / model.opt.timestep))):
        pos = data.qpos[joints[axis]]
        data.ctrl[:] = 0.0
        data.ctrl[act] = speed if target is None else max(-speed, min(speed, 10 * (target - pos)))
        mujoco.mj_step(model, data)
        contacts = set()
        for c in data.contact[: data.ncon]:
            if probe in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == probe else c.geom1
                contacts.add(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other))
        out.append(
            (
                float(data.qpos[joints["x"]]),
                float(data.qpos[joints["y"]]),
                float(data.qpos[joints["z"]]) + realization.start_z() - radius,
                abs(float(data.qvel[joints[axis]])),
                contacts,
            )
        )
    return out


def _reset(model, data, settle):
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    return _drive(model, data, 0.0, "x", settle, 0.0)


# The values the deleted hallway-probe.json fixed. They are literals here on purpose: a test
# that reads them back from the realization would agree with whatever the realization says.
PINNED_LITERALS = {
    "option.gravity": [0.0, 0.0, -9.81],
    "option.timestep": 0.002,
    "probe.radius": 0.1,
    "probe.density": 1000.0,
    "probe.friction[0]": 0.1,
    "probe.max_speed": 0.25,
}
BOTH = [
    "hallway-open/0.1.0/world.json",
    "hallway-corner/0.1.0/world.json",
    "hallway-corner/0.2.0/world.json",
    "hallway-open/0.2.0/world.json",
    "hallway-corner/0.3.0/world.json",
    "hallway-corner/0.4.0/world.json",
    "hallway-open/0.9.0/world.json",
]


def _realization_file(name):
    doc, _ = spec(name)
    return json.loads(
        (SRC / "realizations" / f"{doc['id']}-{doc['content_version']}.mujoco.json").read_text()
    )


@pytest.mark.parametrize("name", BOTH)
def test_each_realization_file_holds_the_pinned_probe_values(name):
    e = _realization_file(name)
    got = {
        "option.gravity": e["option"]["gravity"],
        "option.timestep": e["option"]["timestep"],
        "probe.radius": e["probe"]["radius"],
        "probe.density": e["probe"]["density"],
        "probe.friction[0]": e["probe"]["friction"][0],
        "probe.max_speed": e["probe"]["max_speed"],
    }
    assert got == PINNED_LITERALS
    assert realization.START_Z == 0.75 and realization.start_z() == 0.75


@pytest.mark.parametrize("name", BOTH)
def test_compiled_probe_model_has_the_pinned_physics(name):
    doc, digest = spec(name)
    model = realization.compile_model(realization.to_mjcf(doc, **declared(doc, digest), probe=True))
    probe = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "probe")
    body = model.geom_bodyid[probe]
    assert list(model.opt.gravity) == [0.0, 0.0, -9.81]
    assert model.opt.timestep == 0.002
    assert model.geom_size[probe][0] == pytest.approx(0.1)
    assert model.geom_friction[probe][0] == pytest.approx(0.1)
    assert model.body_mass[body] == pytest.approx(1000.0 * 4 / 3 * math.pi * 0.1**3)
    assert model.body_pos[body][2] == pytest.approx(0.75)
    assert max(abs(v) for v in model.actuator_ctrlrange.flatten()) == pytest.approx(0.25)
    assert not model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONTACT


@pytest.mark.parametrize("key", list(PINNED_LITERALS))
@pytest.mark.parametrize("name", BOTH)
def test_a_realization_that_changes_a_pinned_value_is_unsupported(name, key):
    doc, digest = spec(name)
    given = _realization_file(name)
    other = {
        "option.gravity": lambda: given["option"].update(gravity=[0.0, 0.0, -1.0]),
        "option.timestep": lambda: given["option"].update(timestep=0.004),
        "probe.radius": lambda: given["probe"].update(radius=0.15),
        "probe.density": lambda: given["probe"].update(density=500.0),
        "probe.friction[0]": lambda: given["probe"].update(friction=[0.3, 0.005, 0.0001]),
        "probe.max_speed": lambda: given["probe"].update(max_speed=0.5),
    }
    other[key]()
    with pytest.raises(realization.Unsupported) as info:
        realization.to_mjcf(doc, **declared(doc, digest), realization=given)
    assert f"extension {key} = " in info.value.feature
    assert info.value.feature.endswith(f"contradicts the pinned {PINNED_LITERALS[key]!r}")


def test_gravity_pulls_the_probe_down_at_9_81(probe_model):
    """Free fall from 0.75 m: the sphere bottom (0.65 m up) reaches the floor in sqrt(2h/g)."""
    model, data = probe_model
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    joints, probe = _ids(model)
    assert data.geom_xpos[probe][2] == pytest.approx(0.75)
    while not any(probe in (c.geom1, c.geom2) for c in data.contact[: data.ncon]):
        mujoco.mj_step(model, data)
        assert data.time < 1.0
    assert data.time == pytest.approx(math.sqrt(2 * 0.65 / 9.81), abs=0.01)


def test_probe_settles_on_the_floor_without_penetrating(probe_model):
    model, data = probe_model
    drop = _reset(model, data, settle=2.0)
    assert max(0.0, max(-bottom for _, _, bottom, _, _ in drop)) <= TOL
    assert drop[-1][2] == pytest.approx(0.0, abs=TOL)
    assert "floor" in set().union(*(c for *_, c in drop))


@pytest.mark.parametrize("sign, wall", [(1, "wall-left"), (-1, "wall-right")])
def test_side_walls_stop_the_probe_at_their_inner_face(world, probe_model, sign, wall):
    model, data = probe_model
    doc = world[0]
    radius, speed = _realization()["probe"]["radius"], _realization()["probe"]["max_speed"]
    _reset(model, data, settle=1.5)
    push = _drive(model, data, None, "y", 5.0, sign * speed)
    half = doc["dimensions"]["clear_width"] / 2
    assert max(sign * y + radius - half for _, y, *_ in push) <= TOL
    assert set().union(*(c for *_, c in push)) - {"floor"} == {wall}
    assert max(v for *_, v, _ in push) <= speed + 1e-9


@pytest.mark.parametrize("target", [2.8, -2.8])
def test_open_ends_touch_only_the_floor(probe_model, target):
    model, data = probe_model
    speed = _realization()["probe"]["max_speed"]
    _reset(model, data, settle=1.5)
    run = _drive(model, data, target, "x", 16.0, speed)
    assert run[-1][0] == pytest.approx(target, abs=TOL)
    assert set().union(*(c for *_, c in run)) == {"floor"}
    assert max(abs(y) for _, y, *_ in run) <= TOL


def _snapshot(model, data):
    _, probe = _ids(model)
    return (
        [data.geom_xpos[i].tolist() for i in range(model.ngeom) if i != probe],
        [model.geom_size[i].tolist() for i in range(model.ngeom)],
        [data.site_xpos[i].tolist() for i in range(model.nsite)],
        data.geom_xpos[probe].tolist(),
    )


def test_reset_restores_geometry_places_and_the_probe_start(probe_model):
    model, data = probe_model
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    before = _snapshot(model, data)
    _reset(model, data, settle=0.5)
    _drive(model, data, None, "y", 1.0, 0.25)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    after = _snapshot(model, data)
    for b, a in zip(before[:3], after[:3]):
        assert sum(a, []) == pytest.approx(sum(b, []), abs=TOL)
    assert after[3] == pytest.approx([0.0, 0.0, realization.start_z()], abs=TOL)

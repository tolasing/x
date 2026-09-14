"""Drive the rail-mounted PAROL6 to a target dragged in the Isaac Sim viewport.

This is the cuRobo path, and it is the first motion *planner* on this branch.
Every other path here -- gamepad, VR, autonomy -- runs ``PinocchioArmIK``, a
per-tick damped-least-squares solve. That is a reactive controller: it has no
notion of obstacles and cannot route around the counter, the sink or the arm's
own rail hardware. cuRobo plans a collision-aware trajectory instead, which is
what makes "drop a target anywhere and let it work out how to get there"
possible at all.

Run it, drag ``/World/target`` in the viewport, let go, and the arm plans and
executes a path to it::

    /isaac-sim/python.sh scripts/parol6_curobo.py

**Requires the ``x-curobo`` Docker profile**, the way ``--gamepad`` requires
``x-isaaclab``. cuRobo is a source build against a CUDA 12.8 toolchain that the
plain ``x-base`` image does not carry -- see ``docker/Dockerfile.curobo``.

Deliberately a separate entrypoint rather than a flag on ``parol6_teleop.py``:
that file is already 4400 lines and 66 flags, and none of the numbers recorded
against its ``--scripted-test`` should be able to move because cuRobo exists.
Nothing here is imported by it, and nothing here imports Isaac Lab.

**The rail is in the planned chain.** ``configs/curobo/parol6.yml`` gives cuRobo
seven joints -- ``rail_joint`` plus ``joint1..joint6`` -- against a 6-DOF task,
so the chain is redundant and the carriage is the planner's to move. Without it
the arm reaches a half-annulus 0.10..0.31 m deep and +-80 deg wide about its own
shoulder, and a target dragged anywhere else is simply unreachable; with it the
arm services the counter's whole 3.02 m. ``--pin-rail`` is the A/B.

CLAUDE.md's "Redundancy plus a prismatic joint: the minimum-norm step picks the
rail" is the standing warning against exactly this, and it is answered rather
than ignored: that finding is about an unweighted minimum-norm step, and this
config prices the rail explicitly (``cspace_distance_weight``). Whether the price
is right is an empirical question, so ``--plan-check`` reports carriage excursion
on every goal and ``--rail-weight`` overrides it.

Modes that need neither a stage nor cuRobo run in seconds, because no
``SimulationApp`` is constructed for them at all:

    --print-retract     solve and print the measured retract_config
    --fit-spheres       fit collision spheres to the STL meshes and verify them
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

CUROBO_CONFIG = REPO_ROOT / "configs" / "curobo" / "parol6.yml"

# The draggable goal. Same path the sibling isaac-cobot project uses and the same
# one Isaac Sim's own cuMotion examples use, so anything that already knows to
# look for a target prim finds this one.
TARGET_PRIM_PATH = "/World/target"
# A second, visual-only marker at the MEASURED tool point. CLAUDE.md records a
# session lost to a debug line that printed the flange while the waypoints
# commanded the TCP, 105 mm apart; showing both is cheaper than trusting either.
TCP_MARKER_PATH = "/World/target_measured"

TARGET_SIZE_M = 0.04
# Plan when the goal has moved at least this far, and only once it has stopped.
GOAL_MOVED_M = 2.0e-3
GOAL_MOVED_QUAT = 2.0e-3
# "The arm is standing still", for the re-plan gate.
STATIC_JOINT_VELOCITY = 5.0e-2


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="cuRobo motion planning for the rail-mounted PAROL6.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--headless", action="store_true", help="no display")
    parser.add_argument("--no-render", action="store_true", help="step physics without rendering")
    parser.add_argument(
        "--render-every",
        type=int,
        default=1,
        metavar="N",
        help="render one frame in N physics steps",
    )
    parser.add_argument(
        "--debug-plan",
        action="store_true",
        help="print per-plan timing, success, carriage excursion and final tool error",
    )

    parser.add_argument(
        "--rail-weight",
        type=float,
        default=None,
        metavar="W",
        help=(
            "override the rail's cspace_distance_weight. The config ships 5.0, the "
            "middle of the measured 3-10x ratio between a prismatic column's "
            "magnitude and this short arm's revolute ones -- see CLAUDE.md, "
            "'Redundancy plus a prismatic joint'. Lower makes the planner reach for "
            "the carriage sooner; 1.0 removes the price entirely"
        ),
    )
    parser.add_argument(
        "--pin-rail",
        action="store_true",
        help=(
            "plan the six arm joints about the carriage where it currently stands, "
            "instead of planning the rail too. The A/B against the shipped 7-DOF "
            "chain, and the closest thing here to --rail-mode driven"
        ),
    )

    parser.add_argument(
        "--trajopt-seeds",
        type=int,
        default=4,
        metavar="N",
        help=(
            "trajectory-optimisation seeds. Well under the reference's 12 because "
            "this is an 8 GB card: CLAUDE.md records a GPU OOM in this same cell "
            "that killed Kit from inside the renderer, uncatchable from Python"
        ),
    )
    parser.add_argument(
        "--graph-seeds",
        type=int,
        default=4,
        metavar="N",
        help="graph-search seeds; same GPU budget reasoning as --trajopt-seeds",
    )
    parser.add_argument(
        "--collision-cache-obb",
        type=int,
        default=30,
        metavar="N",
        help="cuboid obstacle slots (Isaac Lab's own default is 150)",
    )
    parser.add_argument(
        "--collision-cache-mesh",
        type=int,
        default=20,
        metavar="N",
        help="mesh obstacle slots (Isaac Lab's own default is 150)",
    )
    parser.add_argument(
        "--obstacle-rescan",
        type=int,
        default=1000,
        metavar="N",
        help="re-read the stage's obstacles every N physics steps; 0 reads once",
    )

    parser.add_argument(
        "--print-retract",
        action="store_true",
        help=(
            "solve the shipped home pose and print the retract_config vector for "
            "configs/curobo/parol6.yml, then exit. Needs neither Isaac Sim nor cuRobo"
        ),
    )
    parser.add_argument(
        "--fit-spheres",
        action="store_true",
        help=(
            "fit collision spheres to the derived URDF's own STL meshes, verify the "
            "fit encloses them, write configs/curobo/parol6_spheres.yml and exit. "
            "Needs cuRobo but no Isaac Sim"
        ),
    )
    parser.add_argument(
        "--spheres-per-link",
        type=int,
        default=24,
        metavar="N",
        help="upper bound on spheres fitted per collision link (--fit-spheres)",
    )
    parser.add_argument(
        "--sphere-surface-radius",
        type=float,
        default=0.005,
        metavar="M",
        help="surface sphere radius handed to cuRobo's fitter (--fit-spheres)",
    )
    parser.add_argument(
        "--draw-spheres",
        action="store_true",
        help=(
            "author the fitted collision spheres as visual-only prims on the stage, "
            "so the fit can be LOOKED at against the arm rather than trusted"
        ),
    )
    parser.add_argument(
        "--plan-check",
        action="store_true",
        help=(
            "plan to a fixed set of goals spanning the work zone AND the rail's "
            "travel, assert, and exit non-zero on failure. The canonical headless "
            "check for this path, the way --scripted-test is for the teleop"
        ),
    )
    parser.add_argument(
        "--plan-check-tolerance",
        type=float,
        default=0.010,
        metavar="M",
        help="worst tool error --plan-check accepts",
    )
    parser.add_argument(
        "--settle-steps",
        type=int,
        default=600,
        metavar="N",
        help=(
            "physics steps to settle the home pose before planning. Generous for "
            "the reason CLAUDE.md records against the Arctos, where an assumed "
            "velocity limit made a slew outlast the measurement and faked three "
            "different bugs"
        ),
    )
    return parser.parse_args()


ARGS = _parse_args()

# simulation_app.close() can tear the process down hard enough to drop buffered
# stdout -- CLAUDE.md records it swallowing every PASS line of a completed run and
# leaving it looking like an early return.
sys.stdout.reconfigure(line_buffering=True)

# --print-retract and --fit-spheres touch no stage, so they pay no Isaac Sim
# startup. Everything else does.
_NEEDS_STAGE = not (ARGS.print_retract or ARGS.fit_spheres)

simulation_app = None
if _NEEDS_STAGE:
    from isaacsim import SimulationApp

    # The desktop experience, not the XR one: the whole point of this path is a
    # target dragged with a mouse in the ordinary viewport.
    simulation_app = SimulationApp(
        {
            "headless": ARGS.headless,
            "renderer": "RaytracedLighting",
            "width": 1280,
            "height": 720,
            "multi_gpu": False,
            "limit_cpu_threads": 8,
        },
        experience="/isaac-sim/apps/isaacsim.exp.full.kit",
    )

import numpy as np  # noqa: E402

from parol6.gripper import JAW_JOINT_NAMES  # noqa: E402
from parol6.probe import (  # noqa: E402
    best_conditioned_grasp,
    flange_frame,
    topdown_rotation,
)
from parol6.robot import (  # noqa: E402
    ARM_JOINT_NAMES,
    RAIL_AXIS_LOCAL,
    RAIL_JOINT_NAME,
    TCP_LINK_NAME,
    TOOL_LINK_NAME,
    Parol6UrdfConfig,
    build_parol6_urdf,
    build_parol6_usd,
)
from parol6.scene import (  # noqa: E402
    PAROL6_ROOT,
    WORK_ZONE_AZIMUTH_RAD,
    WORK_ZONE_KEEP_OUT_M,
    WORK_ZONE_RADIUS_M,
    Parol6MountConfig,
    build_parol6_cell,
    verify_mount_frame,
)
from parol6.teleop_math import tcp_from_tool, tcp_offset_vector, tool_from_tcp  # noqa: E402

# Kept identical to parol6_teleop's homing so the two agree on where "home" is.
HOME_RADIUS_M = 0.18
HOME_HEIGHT_M = 0.15
HOME_YAW_DEG = -90.0
HOME_YAW_NUDGE_DEG = (0.0, 5.0, -5.0, 10.0, -10.0)


# --------------------------------------------------------------------------
# Small frame helpers. The arm is yawed 180 degrees to face the counter, and
# CLAUDE.md records that being load-bearing here where the B601 asserts the same
# conversion inert -- so every crossing goes through one place.
# --------------------------------------------------------------------------


def _as_numpy(value) -> np.ndarray:
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value, dtype=np.float64)


def quat_to_matrix(quat_wxyz) -> np.ndarray:
    """Rotation matrix from a (w, x, y, z) quaternion."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm == 0.0:
        raise ValueError("zero quaternion")
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def matrix_to_quat(rotation: np.ndarray) -> np.ndarray:
    """(w, x, y, z) quaternion from a rotation matrix, via the largest diagonal."""
    m = np.asarray(rotation, dtype=np.float64)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    quat = np.array([w, x, y, z], dtype=np.float64)
    return quat / np.linalg.norm(quat)


def world_to_root(
    mount: Parol6MountConfig, position, rotation: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """A world pose in the solver's root (``rail_base``) frame.

    **Rotated, not just offset.** ``base_link`` is yawed 180 degrees to face the
    counter, so a bare subtraction gives a point mirrored about the mount, which a
    solver answers with a plausible pose in the wrong place -- the exact wording
    ``parol6_teleop`` uses at its own homing conversion, for the same reason.
    """
    mount_rotation = np.asarray(mount.rotation_matrix, dtype=np.float64)
    root = np.asarray(mount.root_position, dtype=np.float64)
    local = mount_rotation.T @ (np.asarray(position, dtype=np.float64) - root)
    return local, mount_rotation.T @ np.asarray(rotation, dtype=np.float64)


def root_to_world(
    mount: Parol6MountConfig, position, rotation: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The inverse of :func:`world_to_root`."""
    mount_rotation = np.asarray(mount.rotation_matrix, dtype=np.float64)
    root = np.asarray(mount.root_position, dtype=np.float64)
    world = root + mount_rotation @ np.asarray(position, dtype=np.float64)
    return world, mount_rotation @ np.asarray(rotation, dtype=np.float64)


# --------------------------------------------------------------------------
# The config, and the two path traps that come with it
# --------------------------------------------------------------------------


def load_robot_cfg(*, rail_weight: float | None = None, locked_rail: float | None = None) -> dict:
    """``configs/curobo/parol6.yml``, with its paths resolved to absolute.

    **This resolution is not optional and its absence is silent.** cuRobo's own
    loader joins ``urdf_path``/``asset_root_path`` against
    ``curobo.util_file.get_assets_path()`` and ``collision_spheres`` against
    ``get_robot_configs_path()`` -- both inside cuRobo's *install* -- with no
    repo-relative resolution anywhere. Left alone it looks inside its own package
    and reports a missing file that is sitting right here. The config file says so
    too; this is the code that honours it.
    """
    from curobo.util_file import load_yaml

    if not CUROBO_CONFIG.is_file():
        raise SystemExit(f"missing cuRobo config: {CUROBO_CONFIG}")
    robot_cfg = load_yaml(str(CUROBO_CONFIG))["robot_cfg"]
    kinematics = robot_cfg["kinematics"]
    kinematics["urdf_path"] = str(REPO_ROOT / kinematics["urdf_path"])
    kinematics["asset_root_path"] = str(REPO_ROOT / kinematics["asset_root_path"])
    kinematics["collision_spheres"] = str(CUROBO_CONFIG.parent / kinematics["collision_spheres"])

    urdf = Path(kinematics["urdf_path"])
    if not urdf.is_file():
        raise SystemExit(
            f"missing derived URDF: {urdf}\n"
            "It is a gitignored build artifact -- run parol6_robot.build_parol6_urdf() "
            "(or any entrypoint that does) first."
        )
    spheres = Path(kinematics["collision_spheres"])
    if not spheres.is_file():
        raise SystemExit(
            f"missing collision spheres: {spheres}\n"
            "Generate them with:  parol6_curobo.py --fit-spheres"
        )

    # **The config and the code must not drift.** Both name the same links and the
    # same DOF ordering, from two files, and a rename on one side is silent on the
    # other: cuRobo would happily plan to a frame that no longer exists under that
    # name, or order a joint vector that no longer matches the articulation. This
    # repo's rule is one source per number; where that is impossible, check.
    if kinematics["ee_link"] != TCP_LINK_NAME:
        raise SystemExit(
            f"{CUROBO_CONFIG.name} plans to ee_link '{kinematics['ee_link']}' but "
            f"parol6_robot.TCP_LINK_NAME is '{TCP_LINK_NAME}'"
        )
    expected_dofs = list(Parol6UrdfConfig().dof_names)
    if list(kinematics["cspace"]["joint_names"]) != expected_dofs:
        raise SystemExit(
            f"{CUROBO_CONFIG.name}'s cspace.joint_names "
            f"{kinematics['cspace']['joint_names']} is not the articulation's own "
            f"DOF order {expected_dofs}"
        )

    cspace = kinematics["cspace"]
    if rail_weight is not None:
        index = cspace["joint_names"].index(RAIL_JOINT_NAME)
        cspace["cspace_distance_weight"][index] = float(rail_weight)
        print(f"[parol6_curobo] rail cspace_distance_weight overridden to {rail_weight}")

    if locked_rail is not None:
        # --pin-rail: take the rail out of the optimised set by locking it where
        # the carriage actually stands. Locked at a MEASURED value, not at 0 --
        # locking it at the model's neutral would plan every pose for a robot
        # parked at rail centre, which is the same staleness CLAUDE.md records
        # PinocchioArmIK.set_fixed_joint existing to prevent (a missing sync there
        # read as a 364.6 mm solver-frame residual).
        kinematics["lock_joints"][RAIL_JOINT_NAME] = float(locked_rail)
        print(f"[parol6_curobo] --pin-rail: rail_joint locked at {locked_rail:+.4f} m")

    return robot_cfg


def planned_joint_names(robot_cfg: dict) -> list[str]:
    """The joints cuRobo will actually optimise: cspace minus the locked ones."""
    kinematics = robot_cfg["kinematics"]
    locked = set(kinematics.get("lock_joints") or {})
    return [name for name in kinematics["cspace"]["joint_names"] if name not in locked]


# --------------------------------------------------------------------------
# --print-retract
# --------------------------------------------------------------------------


def solve_home(urdf_path: Path, mount: Parol6MountConfig):
    """The arm's shipped home pose, solved the way ``parol6_teleop.main()`` does.

    Returns ``(q_arm, min_sv, roll, tcp_local, fk_error_m)``. The arm only: the
    rail is pinned at 0 because a redundant home solve would put the carriage at
    an arbitrary point of a 2.74 m rail and a different one every run.
    """
    from parol6.arm_ik import PinocchioArmIK

    flange = flange_frame(urdf_path)
    mount_rotation = np.asarray(mount.rotation_matrix, dtype=np.float64)
    home_x, home_y = mount.to_world(HOME_RADIUS_M, 0.0)
    world_home = np.array([home_x, home_y, mount.surface_z + HOME_HEIGHT_M], dtype=np.float64)
    tcp_local = mount_rotation.T @ (world_home - np.asarray(mount.root_position, dtype=np.float64))
    offset = tcp_offset_vector(flange)

    def rotation_fn(roll, frame, _fn=topdown_rotation):
        return mount_rotation.T @ _fn(roll, frame)

    solver = PinocchioArmIK(str(urdf_path), list(ARM_JOINT_NAMES), ee_frame=TOOL_LINK_NAME)
    home_yaw = math.radians(HOME_YAW_DEG)
    for nudge in HOME_YAW_NUDGE_DEG:
        # The roll that equals the cell's own azimuth has no solution -- CLAUDE.md
        # records that costing a whole 84-cell sweep once. Nudging clears the band
        # and changes the conditioning not at all.
        roll = home_yaw + math.radians(nudge)
        local_home = tool_from_tcp(rotation_fn(roll, flange), tcp_local, offset)
        q_arm, min_sv = best_conditioned_grasp(
            solver, flange, rotation_fn, local_home, rolls=(roll,)
        )
        if q_arm is not None:
            pose = solver.forward(q_arm)
            tcp_fk = tcp_from_tool(
                np.asarray(pose.rotation, dtype=np.float64),
                np.asarray(pose.translation, dtype=np.float64),
                offset,
            )
            return q_arm, min_sv, roll, tcp_local, float(np.linalg.norm(tcp_fk - tcp_local))
    return None, -1.0, home_yaw, tcp_local, float("nan")


def print_retract() -> int:
    """Solve home and print the ``retract_config`` line for the config file."""
    urdf_path = build_parol6_urdf(Parol6UrdfConfig())
    mount = Parol6MountConfig()
    q_arm, min_sv, roll, tcp_local, fk_error = solve_home(urdf_path, mount)
    if q_arm is None:
        print("FAIL: no home solution at any nudge off --home-yaw", flush=True)
        return 1

    dof_names = list(Parol6UrdfConfig().dof_names)
    # Rail at rail centre, jaws authored open. The vector is in the articulation's
    # own DOF order, which is what cspace.joint_names declares.
    full = {RAIL_JOINT_NAME: 0.0}
    full.update(dict(zip(ARM_JOINT_NAMES, (float(v) for v in q_arm))))
    full.update({name: 0.0 for name in JAW_JOINT_NAMES})
    retract = [full[name] for name in dof_names]

    print(f"\nhome TCP, solver frame : {np.round(tcp_local, 6).tolist()}")
    print(f"radius / height        : {math.hypot(tcp_local[0], tcp_local[1]):.4f} m / {tcp_local[2]:.4f} m")
    print(f"roll used              : {math.degrees(roll):+.1f} deg")
    print(f"min_sv                 : {min_sv:.4f}")
    print(f"FK cross-check         : {fk_error * 1000.0:.4f} mm")
    print(f"\ncspace.joint_names:\n  {dof_names}")
    print("\nretract_config:")
    print(f"      retract_config: [{', '.join(f'{v:.6f}' for v in retract)}]")
    if fk_error > 1.0e-3:
        print(f"\nFAIL: FK cross-check {fk_error * 1000.0:.3f} mm exceeds 1 mm", flush=True)
        return 1
    print("\nPASS: home pose solved and cross-checked by forward kinematics", flush=True)
    return 0


# --------------------------------------------------------------------------
# --fit-spheres
# --------------------------------------------------------------------------


def link_collision_meshes(urdf_path: Path, link_names) -> dict[str, str]:
    """Absolute mesh path per link, read off the derived URDF.

    Every ``<collision>`` in the derived URDF has an IDENTITY origin (checked
    below rather than assumed), so mesh coordinates ARE link coordinates and a
    sphere fitted to the mesh needs no transform to land in the link frame. That
    is the assumption the whole sphere file rests on, so it is asserted here.
    """
    import xml.etree.ElementTree as ET

    root = ET.parse(urdf_path).getroot()
    meshes: dict[str, str] = {}
    for link in root.findall("link"):
        name = link.get("name")
        if name not in link_names:
            continue
        for collision in link.findall("collision"):
            origin = collision.find("origin")
            if origin is not None:
                xyz = [float(v) for v in (origin.get("xyz") or "0 0 0").split()]
                rpy = [float(v) for v in (origin.get("rpy") or "0 0 0").split()]
                if any(abs(v) > 1e-9 for v in (*xyz, *rpy)):
                    raise SystemExit(
                        f"link '{name}' has a non-identity collision origin "
                        f"(xyz={xyz} rpy={rpy}). Sphere centres would need that "
                        "transform applied; this fitter assumes mesh frame == link frame."
                    )
            mesh = collision.find("geometry/mesh")
            if mesh is None:
                raise SystemExit(f"link '{name}' has a non-mesh collision shape")
            meshes[name] = mesh.get("filename")
    missing = [name for name in link_names if name not in meshes]
    if missing:
        raise SystemExit(f"no collision mesh in the URDF for: {missing}")
    return meshes


def fit_spheres() -> int:
    """Fit collision spheres to the real meshes, verify the fit, write the YAML.

    Hand-authored spheres are exactly the guessing this repo forbids, and they
    matter more than most numbers here: they ARE what the collision check tests.
    The CR5 config this project shipped before says of its own spheres that they
    were "roughly proportioned using the joint offsets ... NOT fit to the actual
    collision mesh geometry" -- a placeholder that would silently let the arm plan
    through the counter.
    """
    from curobo.geom.sphere_fit import SphereFitType
    from curobo.geom.types import Mesh
    from curobo.util_file import load_yaml

    robot_cfg = load_yaml(str(CUROBO_CONFIG))["robot_cfg"]
    kinematics = robot_cfg["kinematics"]
    link_names = list(kinematics["collision_link_names"])
    urdf_path = build_parol6_urdf(Parol6UrdfConfig())
    meshes = link_collision_meshes(urdf_path, link_names)
    out_path = CUROBO_CONFIG.parent / Path(kinematics["collision_spheres"]).name

    print(
        f"[parol6_curobo] fitting <= {ARGS.spheres_per_link} spheres per link to "
        f"{len(link_names)} collision links",
        flush=True,
    )

    fitted: dict[str, list[dict]] = {}
    worst_overshoot = 0.0
    worst_link = ""
    total = 0
    for name in link_names:
        mesh = Mesh(name=name, file_path=meshes[name], pose=[0, 0, 0, 1, 0, 0, 0])
        spheres = mesh.get_bounding_spheres(
            n_spheres=ARGS.spheres_per_link,
            surface_sphere_radius=ARGS.sphere_surface_radius,
            fit_type=SphereFitType.VOXEL_VOLUME_SAMPLE_SURFACE,
        )
        entries = [
            {"center": [round(float(v), 6) for v in s.position], "radius": round(float(s.radius), 6)}
            for s in spheres
        ]
        fitted[name] = entries
        total += len(entries)

        # **Verify the fit encloses the mesh.** A sphere set that does not is a
        # collision check that silently passes through geometry -- the same class
        # of failure as the contact offset PhysX discarded without a word.
        vertices = np.asarray(mesh.get_trimesh_mesh().vertices, dtype=np.float64)
        centres = np.array([e["center"] for e in entries], dtype=np.float64)
        radii = np.array([e["radius"] for e in entries], dtype=np.float64)
        distance = np.linalg.norm(vertices[:, None, :] - centres[None, :, :], axis=2) - radii[None, :]
        overshoot = float(np.max(np.min(distance, axis=1)))
        if overshoot > worst_overshoot:
            worst_overshoot, worst_link = overshoot, name
        print(
            f"  {name:16s} {len(entries):3d} spheres   worst vertex "
            f"{overshoot * 1000.0:+7.2f} mm outside",
            flush=True,
        )

    buffer_m = float(kinematics.get("collision_sphere_buffer", 0.0))
    header = f"""# cuRobo collision spheres for the rail-mounted PAROL6 with the SSG-48.
#
# GENERATED -- do not hand-edit. Regenerate with:
#
#     /isaac-sim/python.sh scripts/parol6_curobo.py --fit-spheres
#
# Fitted to the derived URDF's own <collision> STL meshes, not proportioned off
# the joint offsets. Every <collision> origin in that URDF is IDENTITY, checked
# at fit time, so mesh coordinates are link coordinates and these centres need no
# further transform -- that is the assumption this whole file rests on.
#
# fit type              : SphereFitType.VOXEL_VOLUME_SAMPLE_SURFACE
# spheres per link      : <= {ARGS.spheres_per_link}
# surface sphere radius : {ARGS.sphere_surface_radius} m
# total spheres         : {total}
#
# Worst enclosure error : {worst_overshoot * 1000.0:+.2f} mm on '{worst_link}'
#   (the furthest any mesh vertex lies OUTSIDE the nearest sphere's surface;
#    negative means every vertex is enclosed). configs/curobo/parol6.yml adds
#    collision_sphere_buffer: {buffer_m} m on top of these radii, so an overshoot
#    smaller than that is covered. A sphere set that does not enclose its mesh is
#    a collision check that passes through geometry without a word.
#
# Look at the fit rather than trusting it:
#     /isaac-sim/python.sh scripts/parol6_curobo.py --draw-spheres

collision_spheres:
"""
    lines = [header]
    for name in link_names:
        lines.append(f"  {name}:\n")
        for entry in fitted[name]:
            centre = ", ".join(f"{v:.6f}" for v in entry["center"])
            lines.append(f"    - center: [{centre}]\n      radius: {entry['radius']:.6f}\n")
        lines.append("\n")
    out_path.write_text("".join(lines))

    print(f"\nwrote {out_path}  ({total} spheres over {len(link_names)} links)", flush=True)
    print(
        f"worst enclosure error {worst_overshoot * 1000.0:+.2f} mm on '{worst_link}', "
        f"against a {buffer_m * 1000.0:.1f} mm collision_sphere_buffer",
        flush=True,
    )
    if worst_overshoot > buffer_m:
        print(
            f"\nFAIL: the fit leaves geometry {worst_overshoot * 1000.0:.2f} mm outside "
            f"the spheres, more than the {buffer_m * 1000.0:.1f} mm buffer covers. "
            "Raise --spheres-per-link or collision_sphere_buffer.",
            flush=True,
        )
        return 1
    print("\nPASS: fitted spheres enclose every collision mesh", flush=True)
    return 0


# --------------------------------------------------------------------------
# The stage
# --------------------------------------------------------------------------


def build_scene():
    """The PAROL6 kitchen cell, built in ``parol6_teleop.main()``'s exact order.

    That order is not stylistic. CLAUDE.md's standing rule is that everything
    physics-related is authored **before** ``World()``/``world.reset()``: a physics
    tensor view created after PhysX initializes them is invalidated.
    """
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.experimental.prims import Articulation, RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics

    from parol6.kitchen_scene import build_kitchen
    from parol6.rail import build_parol6_rail

    config = Parol6UrdfConfig()
    mount = Parol6MountConfig()
    print(
        "[parol6_curobo] building the arm; the first run fetches ~18 MB of upstream "
        "description and re-imports it, which takes a few minutes",
        flush=True,
    )
    urdf_path = build_parol6_urdf(config)
    flange = flange_frame(urdf_path)
    usd_path = build_parol6_usd(config)

    if not SimulationManager.switch_physics_engine("physx", verbose=True):
        raise RuntimeError("Could not switch Isaac Sim to PhysX")

    context = omni.usd.get_context()
    if not context.new_stage():
        raise RuntimeError("Isaac Sim could not create the stage")
    for _ in range(4):
        simulation_app.update()
    stage = context.get_stage()
    if stage is None:
        raise RuntimeError("Isaac Sim did not hand back a stage")

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    physics_scene = UsdPhysics.Scene.Define(stage, Sdf.Path("/World/PhysicsScene"))
    physics_scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
    physics_scene.CreateGravityMagnitudeAttr().Set(9.81)

    dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/DomeLight"))
    dome.CreateIntensityAttr().Set(450.0)
    dome.CreateColorAttr().Set(Gf.Vec3f(0.94, 0.96, 1.0))

    build_kitchen(stage)
    build_parol6_rail(stage)
    for _ in range(8):
        simulation_app.update()
    cell = build_parol6_cell(stage, usd_path, mount)
    for _ in range(8):
        simulation_app.update()

    # The goal conversion below projects through the mount's rotation, so the mount
    # adding nothing but the yaw it claims is asserted rather than assumed.
    verify_mount_frame(stage, mount)

    world = World()
    robot = Articulation(cell.articulation_path)
    tool = RigidPrim(cell.tool_link_path, reset_xform_op_properties=False)
    world.reset()
    world.step(render=not ARGS.no_render)
    if not world.is_playing():
        raise RuntimeError("Physics timeline did not start")

    dof_names = list(robot.dof_names)
    expected = list(config.dof_names)
    missing = [name for name in expected if name not in dof_names]
    if missing:
        raise RuntimeError(f"articulation is missing DOFs {missing}; it reports {dof_names}")
    print(f"[parol6_curobo] {len(dof_names)} DOFs: {dof_names}", flush=True)
    return world, robot, tool, stage, cell, mount, flange, urdf_path, dof_names


def joint_command(dof_names: list[str], values: dict[str, float]) -> np.ndarray:
    """A full DOF command, filled BY NAME.

    The repo's first convention, and it earns its keep here: ``rail_joint`` lands
    at DOF 0, ahead of every arm joint, so any index this might have hardcoded
    moved the day the rail arrived.
    """
    command = np.zeros(len(dof_names), dtype=np.float32)
    for name, value in values.items():
        command[dof_names.index(name)] = value
    return command


def measured_tcp(tool, flange) -> tuple[np.ndarray, np.ndarray]:
    """World pose of the TOOL POINT, and of the flange it is measured from.

    Both are returned, and both get labelled wherever they are printed. CLAUDE.md
    records a session lost to a debug line that reported the flange while the
    waypoints commanded the TCP -- 105 mm apart, which made a correctly seated
    grasp look like a friction pinch.
    """
    positions, quaternions = tool.get_world_poses()
    flange_t = _as_numpy(positions)[0]
    flange_R = quat_to_matrix(_as_numpy(quaternions)[0])
    return tcp_from_tool(flange_R, flange_t, tcp_offset_vector(flange)), flange_t


# --------------------------------------------------------------------------
# The target prim
# --------------------------------------------------------------------------


def author_target(stage, position: np.ndarray, rotation: np.ndarray) -> None:
    """A draggable goal marker, and a second one showing where the tool actually is.

    Plain USD rather than ``isaacsim.core.api.objects.VisualCuboid``: that class
    lives under ``extsDeprecated`` on 6.0.1, and a bare ``Xform`` + ``Cube`` is
    what the viewport manipulator edits anyway. Neither prim carries any physics
    API -- a goal marker that fell to the floor would be a poor goal.
    """
    from pxr import Gf, Sdf, UsdGeom

    for path, colour, size in (
        (TARGET_PRIM_PATH, (0.15, 0.75, 0.30), TARGET_SIZE_M),
        (TCP_MARKER_PATH, (0.95, 0.75, 0.10), TARGET_SIZE_M * 0.45),
    ):
        xform = UsdGeom.Xform.Define(stage, Sdf.Path(path))
        xform.AddTranslateOp().Set(Gf.Vec3d(*(float(v) for v in position)))
        xform.AddOrientOp().Set(Gf.Quatf(*(float(v) for v in matrix_to_quat(rotation))))
        cube = UsdGeom.Cube.Define(stage, Sdf.Path(f"{path}/geom"))
        cube.CreateSizeAttr().Set(1.0)
        UsdGeom.Xformable(cube).AddScaleOp().Set(Gf.Vec3f(size, size, size))
        cube.CreateDisplayColorAttr().Set([Gf.Vec3f(*colour)])
        cube.CreateDisplayOpacityAttr().Set([0.55])


def read_target(stage) -> tuple[np.ndarray, np.ndarray]:
    """The dragged goal's world pose, read back off the stage each tick."""
    from pxr import Usd, UsdGeom

    prim = stage.GetPrimAtPath(TARGET_PRIM_PATH)
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    transform = np.array(matrix, dtype=np.float64).T
    rotation = transform[:3, :3]
    # Strip any uniform scale the manipulator may have introduced, so the columns
    # stay a rotation and the quaternion conversion below stays valid.
    scale = np.linalg.norm(rotation, axis=0)
    scale[scale == 0.0] = 1.0
    return transform[:3, 3], rotation / scale


def set_marker(stage, path: str, position: np.ndarray, rotation: np.ndarray | None = None) -> None:
    from pxr import Gf, UsdGeom

    xform = UsdGeom.Xformable(stage.GetPrimAtPath(path))
    for op in xform.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            op.Set(Gf.Vec3d(*(float(v) for v in position)))
        elif op.GetOpType() == UsdGeom.XformOp.TypeOrient and rotation is not None:
            op.Set(Gf.Quatf(*(float(v) for v in matrix_to_quat(rotation))))


def set_target_colour(stage, colour: tuple[float, float, float]) -> None:
    """Recolour the goal. Red means the last plan failed.

    Worth the few lines: the reachable set is a half-annulus with a keep-out
    radius and an azimuth limit, so a drag landing somewhere unplannable is the
    COMMON case here, not an edge case, and a silent failure reads to the operator
    exactly like the arm being stuck.
    """
    from pxr import Gf, UsdGeom

    prim = stage.GetPrimAtPath(f"{TARGET_PRIM_PATH}/geom")
    UsdGeom.Gprim(prim).CreateDisplayColorAttr().Set([Gf.Vec3f(*colour)])


def draw_spheres(stage, robot_cfg: dict, articulation_path: str) -> int:
    """Author the fitted collision spheres as visual-only prims on the live arm.

    The composed-scene look at an authored thing that this project insists on
    everywhere else -- the spheres are what the collision check actually tests, so
    being able to see them against the geometry they claim to cover is worth more
    than any number in the fit report. Each sphere is drawn in its own link's
    frame and parented under that link's prim, so they ride the arm as it moves.
    """
    from pxr import Gf, Sdf, UsdGeom

    from curobo.util_file import load_yaml
    from parol6.scene import link_path

    kinematics = robot_cfg["kinematics"]
    spheres = load_yaml(kinematics["collision_spheres"])["collision_spheres"]
    drawn = 0
    for link_name, entries in spheres.items():
        parent = link_path(articulation_path, link_name)
        if not stage.GetPrimAtPath(parent):
            print(f"WARN: no prim at {parent} for link '{link_name}'", flush=True)
            continue
        scope = UsdGeom.Scope.Define(stage, Sdf.Path(f"{parent}/CuroboSpheres"))
        UsdGeom.Imageable(scope).CreatePurposeAttr().Set(UsdGeom.Tokens.default_)
        for index, entry in enumerate(entries):
            sphere = UsdGeom.Sphere.Define(stage, Sdf.Path(f"{parent}/CuroboSpheres/s{index:03d}"))
            sphere.CreateRadiusAttr().Set(float(entry["radius"]))
            UsdGeom.Xformable(sphere).AddTranslateOp().Set(
                Gf.Vec3d(*(float(v) for v in entry["center"]))
            )
            sphere.CreateDisplayColorAttr().Set([Gf.Vec3f(0.20, 0.55, 0.95)])
            sphere.CreateDisplayOpacityAttr().Set([0.30])
            drawn += 1
    print(
        f"[parol6_curobo] drew {drawn} collision spheres under {articulation_path}",
        flush=True,
    )
    return drawn


# --------------------------------------------------------------------------
# The planner
# --------------------------------------------------------------------------


class Parol6Planner:
    """cuRobo ``MotionGen`` wrapped in this cell's frames and this arm's names."""

    def __init__(self, robot_cfg: dict, mount: Parol6MountConfig, dof_names: list[str]):
        from curobo.types.base import TensorDeviceType
        from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig, MotionGenPlanConfig

        self.mount = mount
        self.dof_names = list(dof_names)
        self.robot_cfg = robot_cfg
        self.planned_names = planned_joint_names(robot_cfg)
        self.locked = dict(robot_cfg["kinematics"].get("lock_joints") or {})
        self.tensor_args = TensorDeviceType()

        print(
            f"[parol6_curobo] planning {len(self.planned_names)} joints "
            f"{self.planned_names}; locked {self.locked}",
            flush=True,
        )
        started = time.perf_counter()
        motion_gen_config = MotionGenConfig.load_from_robot_config(
            robot_cfg,
            None,
            tensor_args=self.tensor_args,
            num_trajopt_seeds=ARGS.trajopt_seeds,
            num_graph_seeds=ARGS.graph_seeds,
            interpolation_dt=0.05,
            collision_cache={
                "obb": ARGS.collision_cache_obb,
                "mesh": ARGS.collision_cache_mesh,
            },
            collision_activation_distance=0.02,
        )
        self.motion_gen = MotionGen(motion_gen_config)
        self.plan_config = MotionGenPlanConfig(enable_graph=True, max_attempts=4)
        print(
            f"[parol6_curobo] warming up MotionGen "
            f"(seeds {ARGS.trajopt_seeds}/{ARGS.graph_seeds}, cache "
            f"obb {ARGS.collision_cache_obb} / mesh {ARGS.collision_cache_mesh})",
            flush=True,
        )
        self.motion_gen.warmup(enable_graph=True, warmup_js_trajopt=False)
        print(f"[parol6_curobo] MotionGen ready in {time.perf_counter() - started:.1f} s", flush=True)

    # -- obstacles ---------------------------------------------------------

    def update_world(self, stage) -> int:
        """Read the cell's static geometry into cuRobo's collision world.

        Only the counter/sink and the rail hardware: this scene authors no floor
        plane at all, and the robot and the markers are excluded explicitly.

        The returned count is printed rather than swallowed on purpose. An empty
        or short obstacle list is a collision world that silently contains
        nothing, and the arm would plan straight through the counter while every
        prim looked correct on screen -- the shape of failure CLAUDE.md records
        for the instanceable counter, which ``Usd.PrimRange`` walks past unless
        instance proxies are traversed.
        """
        from curobo.util.usd_helper import UsdHelper

        from parol6.kitchen_scene import KITCHEN_ROOT
        from parol6.rail import PAROL6_RAIL_ROOT

        helper = UsdHelper()
        helper.load_stage(stage)
        world_cfg = helper.get_obstacles_from_stage(
            only_paths=[KITCHEN_ROOT, PAROL6_RAIL_ROOT],
            reference_prim_path=PAROL6_ROOT,
            ignore_substring=[PAROL6_ROOT, TARGET_PRIM_PATH, TCP_MARKER_PATH, "/curobo"],
        ).get_collision_check_world()
        self.motion_gen.update_world(world_cfg)
        count = len(world_cfg.objects) if hasattr(world_cfg, "objects") else 0
        return count

    # -- planning ----------------------------------------------------------

    def joint_state(self, positions: np.ndarray):
        """A cuRobo ``JointState`` for the planned joints, ordered by NAME."""
        from curobo.types.state import JointState

        values = [float(positions[self.dof_names.index(n)]) for n in self.planned_names]
        zeros = self.tensor_args.to_device([0.0] * len(values))
        return JointState(
            position=self.tensor_args.to_device(values),
            velocity=zeros.clone(),
            acceleration=zeros.clone(),
            jerk=zeros.clone(),
            joint_names=list(self.planned_names),
        )

    def goal_pose(self, world_position, world_rotation):
        """A world TCP pose as a cuRobo goal in the solver's root frame."""
        from curobo.types.math import Pose

        local_p, local_R = world_to_root(self.mount, world_position, world_rotation)
        return Pose(
            position=self.tensor_args.to_device(local_p.tolist()),
            quaternion=self.tensor_args.to_device(matrix_to_quat(local_R).tolist()),
        )

    def plan(self, positions: np.ndarray, world_position, world_rotation):
        """Plan to a world TCP pose. Returns ``(path, seconds, status)``.

        ``path`` is a list of per-tick ``{joint_name: value}`` commands, or
        ``None`` if no plan was found.
        """
        # Ordered against cuRobo's OWN joint order, not against the config's.
        # The two should agree -- planned_names is derived from the same file
        # cuRobo loaded -- but "should agree" is how two joints get silently
        # transposed, and a transposed start state is a plan from a pose the arm
        # is not in.
        start = self.joint_state(positions).get_ordered_joint_state(
            self.motion_gen.kinematics.joint_names
        )
        started = time.perf_counter()
        result = self.motion_gen.plan_single(
            start.unsqueeze(0),
            self.goal_pose(world_position, world_rotation),
            # Cloned per call: plan_single consumes and mutates its config.
            self.plan_config.clone() if hasattr(self.plan_config, "clone") else self.plan_config,
        )
        elapsed = time.perf_counter() - started
        success = getattr(result, "success", None)
        if success is None or not bool(success.item()):
            return None, elapsed, str(getattr(result, "status", None) or "no solution")

        plan = self.motion_gen.get_full_js(result.get_interpolated_plan())
        names = list(plan.joint_names)
        values = _as_numpy(plan.position)
        # Resolve BY NAME into the articulation's own ordering, and fill the
        # locked joints from the config rather than hoping cuRobo returned them.
        path = []
        for row in np.atleast_2d(values):
            command = {name: float(row[names.index(name)]) for name in names if name in self.dof_names}
            for name, value in self.locked.items():
                command[name] = float(value)
            path.append(command)
        return path, elapsed, "ok"


# --------------------------------------------------------------------------
# Homing, shared by both run modes
# --------------------------------------------------------------------------


def go_home(world, robot, tool, flange, urdf_path, mount, dof_names):
    """Drive to the shipped home pose and settle there.

    The same pose ``configs/curobo/parol6.yml``'s ``retract_config`` was measured
    at, so the planner's seed and the arm's actual start agree.
    """
    q_arm, min_sv, roll, tcp_local, fk_error = solve_home(urdf_path, mount)
    if q_arm is None:
        raise RuntimeError("no home solution; see parol6_curobo.py --print-retract")

    command = {RAIL_JOINT_NAME: 0.0}
    command.update(dict(zip(ARM_JOINT_NAMES, (float(v) for v in q_arm))))
    command.update({name: 0.0 for name in JAW_JOINT_NAMES})
    robot.set_dof_position_targets(joint_command(dof_names, command))
    render = not ARGS.no_render
    for _ in range(ARGS.settle_steps):
        world.step(render=render)

    reached = _as_numpy(robot.get_dof_positions())[0]
    joint_error = max(
        abs(float(reached[dof_names.index(name)]) - value) for name, value in command.items()
    )
    tcp_world, flange_world = measured_tcp(tool, flange)
    tcp_root, _ = world_to_root(mount, tcp_world, np.eye(3))
    tool_error = float(np.linalg.norm(tcp_root - tcp_local))

    # Three errors, reported separately. CLAUDE.md, "The trap that faked three
    # different bugs": any one of them alone points at the wrong culprit.
    print(
        f"PASS: parol6 home -- tool {tool_error * 1000.0:.1f} mm, joint "
        f"{joint_error:.4f} rad, solver FK {fk_error * 1000.0:.2f} mm, "
        f"min_sv {min_sv:.3f}, roll {math.degrees(roll):+.1f} deg",
        flush=True,
    )
    print(
        f"[parol6_curobo] home flange={np.round(flange_world, 4).tolist()}  "
        f"tcp={np.round(tcp_world, 4).tolist()}",
        flush=True,
    )
    return tcp_world, tool_error


def home_rotation(mount: Parol6MountConfig, flange) -> np.ndarray:
    """The world-frame top-down grasp rotation the home pose uses."""
    return topdown_rotation(math.radians(HOME_YAW_DEG), flange)


# --------------------------------------------------------------------------
# --plan-check: the canonical headless check for this path
# --------------------------------------------------------------------------


def check_goals(mount: Parol6MountConfig):
    """Goals spanning the work zone AND the rail's travel.

    The rail offsets are the point. The arm alone reaches a half-annulus about its
    own shoulder; a goal 1.2 m down the counter is reachable ONLY if the planner
    moves the carriage, so these rows are what actually exercise the 7-DOF claim
    rather than assuming it. Travel is +-1.3713 m, so +-1.20 stays inside it with
    room for the plan to overshoot slightly.

    Each row is ``(label, rail_offset_m, radius_m, azimuth_deg, height_m)``, with
    radius/azimuth in the arm's own frame about the shoulder at that offset and
    height above the counter top.
    """
    return [
        ("centre", 0.00, 0.20, 0.0, 0.12),
        ("near", 0.00, 0.14, +50.0, 0.12),
        ("far", 0.00, 0.28, -50.0, 0.12),
        ("rail+0.6", +0.60, 0.20, 0.0, 0.12),
        ("rail-0.6", -0.60, 0.20, 0.0, 0.12),
        ("rail+1.2", +1.20, 0.20, 0.0, 0.12),
        ("rail-1.2", -1.20, 0.20, 0.0, 0.12),
    ]


def goal_world_pose(mount: Parol6MountConfig, flange, rail_offset, radius, azimuth_deg, height):
    """World TCP pose of a check goal, about the shoulder at ``rail_offset``.

    The shoulder rides the carriage, so the work zone travels with it -- the same
    thing ``parol6_teleop._live_mount()`` exists for. Derived through the mount's
    own rotation rather than by adding to ``mount_y``, so it stays correct if the
    rail or the yaw is ever re-aimed.
    """
    rotation = np.asarray(mount.rotation_matrix, dtype=np.float64)
    shoulder = np.asarray(mount.root_position, dtype=np.float64) + rotation @ (
        np.asarray(RAIL_AXIS_LOCAL, dtype=np.float64) * float(rail_offset)
    )
    azimuth = math.radians(azimuth_deg)
    local = np.array([radius * math.cos(azimuth), radius * math.sin(azimuth), 0.0])
    world = shoulder + rotation @ local
    return (
        np.array([world[0], world[1], mount.surface_z + height]),
        home_rotation(mount, flange),
    )


def run_plan_check(world, robot, tool, stage, mount, flange, planner, dof_names) -> int:
    """Plan to every check goal, execute it, and assert. Exits non-zero on failure."""
    render = not ARGS.no_render
    obstacles = planner.update_world(stage)
    print(f"[parol6_curobo] collision world: {obstacles} obstacles", flush=True)
    if obstacles == 0:
        print(
            "FAIL: cuRobo's collision world is EMPTY. The arm would plan straight "
            "through the counter while every prim looked correct on screen.",
            flush=True,
        )
        return 1

    print(
        f"\n{'goal':10s} {'plan':>7s} {'steps':>6s} {'tool mm':>8s} "
        f"{'carriage m':>11s} {'want':>7s}  status",
        flush=True,
    )
    failures: list[str] = []
    for label, rail_offset, radius, azimuth, height in check_goals(mount):
        goal_p, goal_R = goal_world_pose(mount, flange, rail_offset, radius, azimuth, height)
        start = _as_numpy(robot.get_dof_positions())[0]
        rail_before = float(start[dof_names.index(RAIL_JOINT_NAME)])
        path, seconds, status = planner.plan(start, goal_p, goal_R)
        if path is None:
            print(f"{label:10s} {seconds:7.2f} {'-':>6s} {'-':>8s} {'-':>11s} "
                  f"{rail_offset:+7.2f}  FAILED ({status})", flush=True)
            failures.append(f"{label}: no plan ({status})")
            continue

        for command in path:
            robot.set_dof_position_targets(joint_command(dof_names, command))
            world.step(render=render)
        # Let the drives catch up to the last waypoint before measuring.
        for _ in range(120):
            world.step(render=render)

        end = _as_numpy(robot.get_dof_positions())[0]
        rail_after = float(end[dof_names.index(RAIL_JOINT_NAME)])
        excursion = rail_after - rail_before
        tcp_world, _ = measured_tcp(tool, flange)
        error = float(np.linalg.norm(tcp_world - goal_p))

        note = "ok"
        if error > ARGS.plan_check_tolerance:
            note = "TOOL ERROR"
            failures.append(
                f"{label}: tool error {error * 1000.0:.1f} mm exceeds "
                f"{ARGS.plan_check_tolerance * 1000.0:.0f} mm"
            )
        # For the far goals the carriage is the only way there, so a plan that
        # reached them without moving it would mean the rail is not really in the
        # chain -- which is exactly the silent failure this row exists to catch.
        # Signed, not absolute: a carriage that ran to -1.2 for a +1.2 goal has
        # travelled the right distance in the wrong direction, which an absolute
        # test would pass. CLAUDE.md records the rail axis sign being "silent --
        # the arm slides the wrong way with every joint position looking healthy".
        elif (
            not ARGS.pin_rail
            and abs(rail_offset) > 0.30
            and rail_after * math.copysign(1.0, rail_offset) < abs(rail_offset) * 0.5
        ):
            note = "RAIL UNUSED"
            failures.append(
                f"{label}: carriage ended at {rail_after:+.3f} m for a goal "
                f"{rail_offset:+.2f} m down the rail -- the rail is not being "
                "planned, or is being planned with the wrong sign"
            )
        print(
            f"{label:10s} {seconds:7.2f} {len(path):6d} {error * 1000.0:8.1f} "
            f"{excursion:+11.3f} {rail_offset:+7.2f}  {note}",
            flush=True,
        )

    print("", flush=True)
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", flush=True)
        print(f"\nFAIL: parol6 cuRobo plan check -- {len(failures)} check(s) failed", flush=True)
        return 1
    print("PASS: parol6 cuRobo plan check -- every goal planned and reached", flush=True)
    return 0


# --------------------------------------------------------------------------
# The interactive drag loop
# --------------------------------------------------------------------------


def run_interactive(world, robot, tool, stage, mount, flange, planner, dof_names) -> int:
    """Watch ``/World/target``; plan to it whenever the operator drops it somewhere new.

    The re-plan gate is the sibling isaac-cobot project's, and every clause earns
    its place: plan when the goal has MOVED, has STOPPED moving (so a drag in
    progress is not chased frame by frame), the arm is STATIC, and no plan is
    already executing. Re-planning from a moving start state is a class of failure
    that gate exists to avoid.
    """
    render = not ARGS.no_render
    obstacles = planner.update_world(stage)
    print(f"[parol6_curobo] collision world: {obstacles} obstacles", flush=True)
    if obstacles == 0:
        print(
            "WARN: cuRobo's collision world is EMPTY -- nothing will be avoided. "
            "Check that the counter and rail prims composed.",
            flush=True,
        )

    print(
        f"\n[parol6_curobo] drag {TARGET_PRIM_PATH} in the viewport and let go. "
        f"Green = planned, red = no plan from here.\n"
        f"[parol6_curobo] the reachable set is a half-annulus "
        f"{WORK_ZONE_KEEP_OUT_M:.2f}..{WORK_ZONE_RADIUS_M:.2f} m and "
        f"+-{math.degrees(WORK_ZONE_AZIMUTH_RAD):.0f} deg about the SHOULDER, "
        f"which rides the rail +-1.37 m.",
        flush=True,
    )

    goal_p, goal_R = read_target(stage)
    last_seen_p, last_seen_R = goal_p.copy(), goal_R.copy()
    planned_p, planned_R = goal_p.copy(), goal_R.copy()
    path: list[dict] | None = None
    index = 0
    step = 0

    while simulation_app.is_running():
        step += 1
        if ARGS.obstacle_rescan and step % ARGS.obstacle_rescan == 0:
            planner.update_world(stage)

        current_p, current_R = read_target(stage)
        positions = _as_numpy(robot.get_dof_positions())[0]
        velocities = _as_numpy(robot.get_dof_velocities())[0]
        static = bool(np.max(np.abs(velocities)) < STATIC_JOINT_VELOCITY)

        moved = (
            np.linalg.norm(current_p - planned_p) > GOAL_MOVED_M
            or np.linalg.norm(current_R - planned_R) > GOAL_MOVED_QUAT
        )
        settled = (
            np.linalg.norm(current_p - last_seen_p) == 0.0
            and np.linalg.norm(current_R - last_seen_R) == 0.0
        )
        if moved and settled and static and path is None:
            new_path, seconds, status = planner.plan(positions, current_p, current_R)
            in_zone = mount.in_work_zone(float(current_p[0]), float(current_p[1]))
            if new_path is None:
                set_target_colour(stage, (0.90, 0.20, 0.15))
                local, _ = world_to_root(mount, current_p, np.eye(3))
                print(
                    f"[parol6_curobo] no plan ({status}) in {seconds:.2f} s. goal "
                    f"world={np.round(current_p, 4).tolist()} "
                    f"root={np.round(local, 4).tolist()} "
                    f"in_work_zone={in_zone} (about the carriage's CURRENT shoulder)",
                    flush=True,
                )
            else:
                set_target_colour(stage, (0.15, 0.75, 0.30))
                path, index = new_path, 0
                if ARGS.debug_plan:
                    print(
                        f"[parol6_curobo] planned {len(new_path)} waypoints in "
                        f"{seconds:.2f} s to {np.round(current_p, 4).tolist()}",
                        flush=True,
                    )
            planned_p, planned_R = current_p.copy(), current_R.copy()
        last_seen_p, last_seen_R = current_p.copy(), current_R.copy()

        if path is not None:
            robot.set_dof_position_targets(joint_command(dof_names, path[index]))
            index += 1
            if index >= len(path):
                if ARGS.debug_plan:
                    tcp_world, flange_world = measured_tcp(tool, flange)
                    rail = float(positions[dof_names.index(RAIL_JOINT_NAME)])
                    print(
                        f"[parol6_curobo] done. flange={np.round(flange_world, 4).tolist()} "
                        f"tcp={np.round(tcp_world, 4).tolist()} "
                        f"err={np.linalg.norm(tcp_world - planned_p) * 1000.0:.1f} mm "
                        f"carriage={rail:+.3f} m",
                        flush=True,
                    )
                path, index = None, 0

        tcp_world, _ = measured_tcp(tool, flange)
        set_marker(stage, TCP_MARKER_PATH, tcp_world)
        world.step(render=render and step % ARGS.render_every == 0)
    return 0


# --------------------------------------------------------------------------


def main() -> int:
    if ARGS.print_retract:
        return print_retract()
    if ARGS.fit_spheres:
        return fit_spheres()

    # Runtime half of the image check: torch, cuRobo, and a live CUDA device. The
    # build layer cannot test the device because `docker build` has no GPU.
    sys.path.insert(0, str(REPO_ROOT / "docker"))
    from verify_curobo import check_curobo, check_device, check_torch

    problems = check_torch() + check_curobo()
    problems += check_device() if not problems else []
    if problems:
        for problem in problems:
            print(f"FAIL: {problem}", flush=True)
        print(
            "\nFAIL: cuRobo is not usable in this image. This path needs the "
            "x-curobo Docker profile -- see docker/Dockerfile.curobo.",
            flush=True,
        )
        return 1

    world, robot, tool, stage, cell, mount, flange, urdf_path, dof_names = build_scene()
    home_tcp, _ = go_home(world, robot, tool, flange, urdf_path, mount, dof_names)

    locked_rail = None
    if ARGS.pin_rail:
        locked_rail = float(_as_numpy(robot.get_dof_positions())[0][dof_names.index(RAIL_JOINT_NAME)])
    robot_cfg = load_robot_cfg(rail_weight=ARGS.rail_weight, locked_rail=locked_rail)

    author_target(stage, home_tcp, home_rotation(mount, flange))
    if ARGS.draw_spheres:
        draw_spheres(stage, robot_cfg, cell.articulation_path)

    planner = Parol6Planner(robot_cfg, mount, dof_names)

    # **Assert the frame conversion rather than trusting it.** The arm is yawed
    # 180 degrees, and CLAUDE.md records that being load-bearing here where the
    # B601 asserts the same conversion inert -- skip it there and the operator's
    # left/right AND forward/back both invert. A round trip through both
    # directions is the cheapest thing that would catch a sign.
    round_trip = root_to_world(mount, *world_to_root(mount, home_tcp, np.eye(3)))[0]
    residual = float(np.linalg.norm(round_trip - home_tcp))
    if residual > 1.0e-9:
        raise RuntimeError(f"world<->root round trip is not the identity ({residual:.2e} m)")
    print(f"PASS: parol6 world<->root conversion round-trips ({residual:.1e} m)", flush=True)

    if ARGS.plan_check:
        return run_plan_check(world, robot, tool, stage, mount, flange, planner, dof_names)
    return run_interactive(world, robot, tool, stage, mount, flange, planner, dof_names)


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except BaseException:
        # Print it HERE. Left to propagate it is swallowed whole by
        # simulation_app.close() and the run ends silently at exit 0 -- which is
        # how parol6_teleop.py's first run looked like "the app started and
        # stopped".
        traceback.print_exc()
        code = 1
    # Flush, then exit WITHOUT calling simulation_app.close(). Measured on
    # parol6_sim_check.py:
    #
    #   raise SystemExit(1) after close()  -> process exits 0
    #   os._exit(1)         after close()  -> process exits 0
    #   os._exit(1)         before close() -> process exits 1
    #
    # close() does not return: Kit tears the process down from inside it and sets
    # the status itself, so anything after it is dead code. Without this,
    # --plan-check cannot fail, which for a check whose whole point is that it
    # asserts would be worse than useless.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)

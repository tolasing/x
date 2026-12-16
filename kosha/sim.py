"""Kosha running in PhysX: DOFs by name, arm and finger targets, wheel speeds and torque clamps, base pose and speed,
wheel loads, encoder counts, and the whole robot's centre of mass. Needs a running SimulationApp; create it after
the stage is built and before world.reset()."""

from __future__ import annotations

import math

import numpy as np

from kosha import drive
from kosha.robot import (
    ARM_JOINTS,
    ASSUMED_CARRIER_MASS_KG,
    ASSUMED_WHEEL_MASS_KG,
    FINGER_OPEN_M,
    POSES,
    SIDES,
    SUSPENSION_K_N_PER_M,
    SUSPENSION_PRELOAD_N,
    WHEEL_PEAK_NM,
)
from kosha.scene import WORLD_ROBOT, as_numpy, find_articulation_root, quat_wxyz_to_matrix, yaw_of

GRAVITY = 9.81


class KoshaSim:
    def __init__(self, world, stage, *, render: bool) -> None:
        from isaacsim.core.experimental.prims import Articulation

        self.world, self.render = world, render
        self.root_path = find_articulation_root(stage, WORLD_ROBOT)
        self.articulation = Articulation(self.root_path)

    # -- setup -------------------------------------------------------------------------------------------------
    def reset(self) -> None:
        self.world.reset()
        self.world.step(render=False)
        if not self.world.is_playing():
            raise RuntimeError("physics timeline did not start")
        self.on_play()

    def on_play(self) -> None:
        """Names and targets, again after every Stop -> Play (PhysX rebuilds the articulation from the USD)."""
        art = self.articulation
        self.dof_names = list(art.dof_names)
        self.index = {n: i for i, n in enumerate(self.dof_names)}
        self.link_names = list(art.link_names)
        lower, upper = (as_numpy(v)[0] for v in art.get_dof_limits())
        self.lower, self.upper = lower, upper
        self.targets = as_numpy(art.get_dof_position_targets())[0].astype(np.float32)
        self.velocity_targets = np.zeros(len(self.dof_names), dtype=np.float32)
        self.max_efforts = as_numpy(art.get_dof_max_efforts())[0].astype(np.float32)
        self.arm_idx = {s: [self.index[f"{s}_{j}"] for j in ARM_JOINTS] for s in SIDES}
        self.finger_idx = {s: (self.index[f"{s}_gripper_joint1"], self.index[f"{s}_gripper_joint2"]) for s in SIDES}
        self.wheel_idx = {s: self.index[f"{s}_wheel_joint"] for s in SIDES}
        self.suspension_idx = {s: self.index[f"{s}_suspension"] for s in SIDES}
        self.suspension_target = float(self.targets[self.suspension_idx["left"]])
        q = self.q()
        self._wheel_raw = {s: float(q[self.wheel_idx[s]]) for s in SIDES}
        self._wheel_total = dict(self._wheel_raw)

    # -- state -------------------------------------------------------------------------------------------------
    def q(self) -> np.ndarray:
        return as_numpy(self.articulation.get_dof_positions())[0]

    def qd(self) -> np.ndarray:
        return as_numpy(self.articulation.get_dof_velocities())[0]

    def base_pose(self) -> tuple[np.ndarray, np.ndarray]:
        positions, orientations = self.articulation.get_world_poses()  # quaternion wxyz
        return as_numpy(positions)[0].copy(), quat_wxyz_to_matrix(as_numpy(orientations)[0])

    def base_yaw(self) -> float:
        return yaw_of(self.base_pose()[1])

    def base_velocity(self) -> tuple[np.ndarray, np.ndarray]:
        """Linear and angular velocity of base_link, world frame."""
        linear, angular = self.articulation.get_velocities()
        return as_numpy(linear)[0], as_numpy(angular)[0]

    def forward_speed(self) -> float:
        linear, _ = self.base_velocity()
        return float(self.base_pose()[1][:, 0] @ linear)

    def pitch_roll_deg(self) -> tuple[float, float]:
        rotation = self.base_pose()[1]
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, -rotation[2, 0]))))
        roll = math.degrees(math.atan2(rotation[2, 1], rotation[2, 2]))
        return pitch, roll

    def wheel_angles(self) -> tuple[float, float]:
        """Each wheel's angle since start, unwrapped. PhysX reports an unlimited revolute joint wrapped to +-pi
        (the base check measured the odometry 28% off round a square before this), so each read adds the wrapped
        change since the last one. Read it at least every 0.14 s: half a turn at the motors' 205 rpm."""
        q = self.q()
        for s in SIDES:
            raw = float(q[self.wheel_idx[s]])
            self._wheel_total[s] += math.remainder(raw - self._wheel_raw[s], 2.0 * math.pi)
            self._wheel_raw[s] = raw
        return self._wheel_total["left"], self._wheel_total["right"]

    def encoder_counts(self) -> tuple[int, int]:
        left, right = self.wheel_angles()
        return drive.counts(left), drive.counts(right)

    def wheel_loads(self) -> dict[str, float]:
        """The floor's push on each drive wheel [N]: what its axle carries across the axle, plus the wheel."""
        forces, _ = self.articulation.get_link_incoming_joint_force()
        forces = as_numpy(forces)[0]
        out = {}
        for s in SIDES:
            f = forces[self.link_names.index(f"{s}_wheel")]
            # the wheel joint's axis is the link's y, so the axle carries x and z (both turn with the wheel)
            out[s] = float(np.hypot(f[0], f[2])) + ASSUMED_WHEEL_MASS_KG * GRAVITY
        return out

    def spring_forces(self) -> dict[str, float]:
        """Each suspension spring's push [N] from its measured compression (the drive model, not a measurement)."""
        q = self.q()
        return {s: SUSPENSION_K_N_PER_M * (float(q[self.suspension_idx[s]]) - self.suspension_target) for s in SIDES}

    def link_masses(self) -> np.ndarray:
        return as_numpy(self.articulation.get_link_masses())[0]

    def total_mass(self) -> float:
        return float(self.link_masses().sum())

    def link_transforms(self) -> np.ndarray:
        """(links, 7): position, quaternion xyzw, world frame (PhysX's own order)."""
        raw = as_numpy(self.articulation._physics_articulation_view.get_link_transforms())
        return raw.reshape(len(self.link_names), 7)

    def link_position(self, name: str) -> np.ndarray:
        return self.link_transforms()[self.link_names.index(name), :3].copy()

    def link_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        t = self.link_transforms()[self.link_names.index(name)]
        x, y, z, w = t[3:]
        return t[:3].copy(), quat_wxyz_to_matrix([w, x, y, z])

    def centre_of_mass(self) -> np.ndarray:
        """The whole robot's CoM, world frame, from every link's mass and CoM."""
        coms, _ = self.articulation.get_link_coms()  # link frame
        coms = as_numpy(coms)[0]
        masses = self.link_masses()
        transforms = self.link_transforms()
        total = np.zeros(3)
        for i, t in enumerate(transforms):
            x, y, z, w = t[3:]
            total += masses[i] * (t[:3] + quat_wxyz_to_matrix([w, x, y, z]) @ coms[i])
        return total / masses.sum()

    # -- commands ----------------------------------------------------------------------------------------------
    def arm_targets(self, side: str, q: np.ndarray) -> None:
        idx = self.arm_idx[side]
        self.targets[idx] = np.clip(np.asarray(q, np.float32), self.lower[idx], self.upper[idx])

    def finger_targets(self, side: str, travel_m: float) -> None:
        """Each finger's travel [m] (the gap is twice this). Both are driven: the importer drops the mimic."""
        a, b = self.finger_idx[side]
        self.targets[a] = travel_m
        self.targets[b] = -travel_m

    def pose(self, name: str, fingers_m: float = FINGER_OPEN_M) -> None:
        for s in SIDES:
            self.arm_targets(s, np.asarray(POSES[name]))
            self.finger_targets(s, fingers_m)

    def apply_targets(self) -> None:
        self.articulation.set_dof_position_targets(self.targets)
        self.articulation.set_dof_velocity_targets(self.velocity_targets)

    def drive_wheels(self, left_rad_s: float, right_rad_s: float, max_torque: float = WHEEL_PEAK_NM) -> None:
        self.velocity_targets[self.wheel_idx["left"]] = left_rad_s
        self.velocity_targets[self.wheel_idx["right"]] = right_rad_s
        for s in SIDES:
            self.max_efforts[self.wheel_idx[s]] = max_torque
        self.articulation.set_dof_velocity_targets(self.velocity_targets)
        self.articulation.set_dof_max_efforts(self.max_efforts)

    def drive_body(self, v: float, w: float, max_torque: float = WHEEL_PEAK_NM) -> None:
        """Body speed and yaw rate through the sim's calibrated track: with the geometric one, the teleop check
        measured the base turning 106 deg where the sticks asked for 115 (the tyres scrub; drive.py)."""
        self.drive_wheels(*drive.wheel_speeds(v, w, drive.SIM_EFFECTIVE_TRACK_M), max_torque=max_torque)

    def place(self, x: float, y: float, yaw: float = 0.0, *, z: float = 0.0, pose: str = "stow") -> None:
        """The whole robot at rest on the floor at (x, y) facing ``yaw``, arms at ``pose``, springs at q = 0."""
        half = yaw / 2.0
        self.articulation.set_world_poses(
            np.array([[x, y, z + 0.002]], dtype=np.float32),
            np.array([[math.cos(half), 0.0, 0.0, math.sin(half)]], dtype=np.float32),
        )
        zero = np.zeros((1, 3), dtype=np.float32)
        self.articulation.set_velocities(zero, zero)
        self.velocity_targets[:] = 0.0
        self.pose(pose)
        positions = self.q().astype(np.float32)
        for s in SIDES:
            positions[self.arm_idx[s]] = self.targets[self.arm_idx[s]]
            for i in self.finger_idx[s]:
                positions[i] = self.targets[i]
            positions[self.suspension_idx[s]] = 0.0
        self._teleport(positions)

    def _teleport(self, positions: np.ndarray) -> None:
        """Isaac's set_dof_positions also overwrites every position target with the new positions (the xplus
        branch measured it zeroing the springs' preload), so the targets go back after it."""
        self.articulation.set_dof_positions(positions)
        self.articulation.set_dof_velocities(np.zeros_like(positions))
        self.apply_targets()

    def set_link_mass(self, name: str, kg: float) -> None:
        """A link's mass, its inertia scaled with it (a payload in a hand: gripper_base heavier)."""
        index = self.link_names.index(name)
        mass = float(self.link_masses()[index])
        inertia = as_numpy(self.articulation.get_link_inertias())[0][index].reshape(1, 1, 9) * (kg / mass)
        self.articulation.set_link_masses(np.array([[kg]], dtype=np.float32), link_indices=[index])
        self.articulation.set_link_inertias(inertia.astype(np.float32), link_indices=[index])

    def step(self, count: int = 1) -> None:
        for _ in range(count):
            self.world.step(render=self.render)
            self.wheel_angles()  # keep the unwrapped wheel angles current, however long the caller waits


# Static load the springs should carry at q = 0 (SPEC §5.3), and what the floor then sees under each wheel.
EXPECTED_WHEEL_LOAD_N = SUSPENSION_PRELOAD_N + (ASSUMED_WHEEL_MASS_KG + ASSUMED_CARRIER_MASS_KG) * GRAVITY

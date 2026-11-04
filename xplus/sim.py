"""The running robot: named DOFs, the J2/J3 springs applied every step, payload and torque clamps
set at runtime, and PhysX's own gravity terms. Needs a running SimulationApp."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from xplus.arm import ASSUMED_EMPTY_PAYLOAD_KG, PAYLOAD_LINK
from xplus.robot import SIDES, Robot
from xplus.scene import WORLD_ROBOT, as_numpy, find_articulation_root, quat_to_matrix
from xplus.servos import ARM_JOINTS, SPRUNG_JOINTS, servo_for

# The payload is a 35 mm ball; its inertia hardly matters to a hold, but it must scale with its mass.
PAYLOAD_RADIUS_M = 0.0175


@dataclass(frozen=True)
class HoldOutcome:
    errors: dict[str, float]  # |target - reached|, rad
    torques: dict[str, float]  # what each servo's drive pushes, N*m: PhysX's joint force less the spring
    load: dict[str, float]  # |torque| / clamp; 1.0 is a saturated servo
    sag_m: float  # how far the TCP sits below where the commanded pose puts it


class RobotSim:
    """Create it after the stage is built and before ``world.reset()``: it makes every physics view."""

    def __init__(self, world, stage, robot: Robot, *, spring: float, render: bool):
        from isaacsim.core.experimental.prims import Articulation, RigidPrim

        self.world = world
        self.robot = robot
        self.spring = spring
        self.render = render
        self.empty_payload = ASSUMED_EMPTY_PAYLOAD_KG
        self.articulation = Articulation(find_articulation_root(stage))
        self._payloads = {
            side: RigidPrim(f"{WORLD_ROBOT}/{side}_{PAYLOAD_LINK}", reset_xform_op_properties=False) for side in SIDES
        }

    def reset(self) -> None:
        self.world.reset()
        self.world.step(render=False)
        if not self.world.is_playing():
            raise RuntimeError("Physics timeline did not start")
        art = self.articulation
        self.dof_names = list(art.dof_names)
        self.index = {name: i for i, name in enumerate(self.dof_names)}
        self.link_names = list(art.link_names)
        stiffness, _ = (as_numpy(v)[0] for v in art.get_dof_gains())
        self.kp = dict(zip(self.dof_names, stiffness))
        self.stall = {f"{side}_{j}": servo_for(self.robot.config, j).stall_nm for side in SIDES for j in ARM_JOINTS}
        self.rated = {f"{side}_{j}": servo_for(self.robot.config, j).rated_nm for side in SIDES for j in ARM_JOINTS}
        self.targets = as_numpy(art.get_dof_position_targets())[0].astype(np.float32)
        self.velocity_targets = np.zeros(len(self.dof_names), dtype=np.float32)

    # -- state ------------------------------------------------------------------------------
    def positions(self) -> np.ndarray:
        return as_numpy(self.articulation.get_dof_positions())[0]

    def positions_by_name(self) -> dict[str, float]:
        return dict(zip(self.dof_names, (float(v) for v in self.positions())))

    def chassis_pose(self) -> tuple[np.ndarray, np.ndarray]:
        positions, orientations = self.articulation.get_world_poses()
        return as_numpy(positions)[0].copy(), quat_to_matrix(as_numpy(orientations)[0])

    def place(self, x: float, y: float, yaw: float = 0.0) -> None:
        """Put the whole robot, at rest and at ready, on the floor at (x, y) facing ``yaw``."""
        half = yaw / 2.0
        self.articulation.set_world_poses(
            np.array([[x, y, 0.001]], dtype=np.float32),
            np.array([[np.cos(half), 0.0, 0.0, np.sin(half)]], dtype=np.float32),
        )
        zero = np.zeros((1, 3), dtype=np.float32)
        self.articulation.set_velocities(zero, zero)
        self.velocity_targets[:] = 0.0
        self.go(self.robot.ready(), teleport=True)

    def chassis_speed(self) -> float:
        """Forward speed of the chassis along its own heading, m/s."""
        linear, _ = self.articulation.get_velocities()
        _, rotation = self.chassis_pose()
        return float(rotation[:, 0] @ as_numpy(linear)[0])

    def payload_position(self, side: str) -> np.ndarray:
        positions, _ = self._payloads[side].get_world_poses()
        return as_numpy(positions)[0].copy()

    def total_mass(self) -> float:
        return float(as_numpy(self.articulation.get_link_masses())[0].sum())

    def link_mass(self, name: str) -> float:
        return float(as_numpy(self.articulation.get_link_masses())[0][self.link_names.index(name)])

    def limits(self) -> tuple[dict[str, float], dict[str, float]]:
        lower, upper = (as_numpy(v)[0] for v in self.articulation.get_dof_limits())
        return dict(zip(self.dof_names, lower)), dict(zip(self.dof_names, upper))

    def errors(self, pose: dict[str, float]) -> dict[str, float]:
        reached = self.positions()
        return {name: abs(float(reached[self.index[name]]) - value) for name, value in pose.items()}

    # -- commands ---------------------------------------------------------------------------
    def go(self, pose: dict[str, float], *, teleport: bool) -> None:
        """Set position targets; with ``teleport``, put the joints there at rest as well."""
        for name, value in pose.items():
            self.targets[self.index[name]] = value
        self.articulation.set_dof_position_targets(self.targets)
        self.articulation.set_dof_velocity_targets(self.velocity_targets)
        if teleport:
            positions = self.positions().astype(np.float32)
            for joint in self.robot.dofs:
                if joint.kind == "suspension":
                    # Height-matched; the spring's target sits below the floor, which is its preload.
                    positions[self.index[joint.name]] = 0.0
                elif joint.kind != "continuous":
                    positions[self.index[joint.name]] = self.targets[self.index[joint.name]]
            self._teleport(positions)

    def _teleport(self, positions: np.ndarray) -> None:
        """Joints put at ``positions`` at rest. Isaac's set_dof_positions also overwrites every position
        target with the new positions (measured: it zeroed the casters' preload), so the targets go back."""
        self.articulation.set_dof_positions(positions)
        self.articulation.set_dof_velocities(np.zeros_like(positions))
        self.articulation.set_dof_position_targets(self.targets)

    def drive_wheels(self, speed_rad_s: float, max_torque: float) -> None:
        for side in SIDES:
            i = self.index[f"{side}_wheel"]
            self.velocity_targets[i] = speed_rad_s
        self.articulation.set_dof_velocity_targets(self.velocity_targets)
        self.set_max_efforts({f"{side}_wheel": max_torque for side in SIDES})

    def set_max_efforts(self, efforts: dict[str, float]) -> None:
        current = as_numpy(self.articulation.get_dof_max_efforts())[0].astype(np.float32)
        for name, value in efforts.items():
            current[self.index[name]] = value
        self.articulation.set_dof_max_efforts(current)

    def clamp_arm(self, side: str, mode: str) -> None:
        """Every servo of one arm limited to its rated (continuous) or stall (brief) torque."""
        table = self.rated if mode == "rated" else self.stall
        self.set_max_efforts({f"{side}_{j}": table[f"{side}_{j}"] for j in ARM_JOINTS})

    def set_payload(self, side: str, kg: float) -> None:
        index = self.link_names.index(f"{side}_{PAYLOAD_LINK}")
        inertia = max(kg, 1e-6) * 0.4 * PAYLOAD_RADIUS_M**2
        self.articulation.set_link_masses(np.array([[kg]], dtype=np.float32), link_indices=[index])
        self.articulation.set_link_inertias(
            np.diag([inertia] * 3).astype(np.float32).reshape(1, 1, 9), link_indices=[index]
        )

    def set_link_mass(self, name: str, kg: float) -> None:
        """Any link's mass, its inertia scaled with it (a heavier load of the same shape)."""
        index = self.link_names.index(name)
        mass = self.link_mass(name)
        inertia = as_numpy(self.articulation.get_link_inertias())[0][index].reshape(1, 1, 9) * (kg / mass)
        self.articulation.set_link_masses(np.array([[kg]], dtype=np.float32), link_indices=[index])
        self.articulation.set_link_inertias(inertia.astype(np.float32), link_indices=[index])

    def step(self, count: int) -> None:
        for _ in range(count):
            self._apply_springs()
            self.world.step(render=self.render)

    def track(self, pose: dict[str, float], steps: int) -> dict[str, float]:
        self.go(pose, teleport=False)
        self.step(steps)
        return self.errors(pose)

    def _apply_springs(self) -> None:
        """Section 2's gravity springs, ideal: at J2 and J3 they cancel ``spring`` of the arm's own
        weight in every pose (the spec's model assumption), from the arm model at the measured pose."""
        efforts = np.zeros(len(self.dof_names), dtype=np.float32)
        if self.spring > 0.0:
            reached = self.positions()
            for side in SIDES:
                q = {j: float(reached[self.index[f"{side}_{j}"]]) for j in ARM_JOINTS}
                own = self.robot.arm.holding_torques(q, 0.0)
                for joint in SPRUNG_JOINTS:
                    efforts[self.index[f"{side}_{joint}"]] = self.spring * own[joint]
        self.articulation.set_dof_efforts(efforts)
        self.efforts = efforts

    # -- PhysX's own gravity terms ----------------------------------------------------------
    def gravity(self) -> np.ndarray:
        """Torque each DOF needs to hold its load against gravity, in DOF order. Read off the physics
        view directly: for a floating base PhysX puts the root's 6 terms first, and Isaac's wrapper
        (get_dof_gravity_compensation_forces) slices the first D columns, returning root terms as DOFs."""
        raw = as_numpy(self.articulation._physics_articulation_view.get_gravity_compensation_forces())
        raw = raw.reshape(1, -1)[0]
        return raw[len(raw) - len(self.dof_names) :]

    def gravity_sweep(self, side: str, poses: list[dict[str, float]]) -> tuple[np.ndarray, np.ndarray]:
        """Per pose and J1..J5: the arm's own holding torque, and the torque per kg in the hand."""
        saved = self.positions().astype(np.float32)
        dofs = [self.index[f"{side}_{j}"] for j in ARM_JOINTS[:5]]
        readings = []
        for payload in (self.empty_payload, self.empty_payload + 1.0):
            self.set_payload(side, payload)
            rows = []
            for pose in poses:
                positions = saved.copy()
                for j in ARM_JOINTS:
                    positions[self.index[f"{side}_{j}"]] = pose.get(j, 0.0)
                self.articulation.set_dof_positions(positions)
                rows.append(self.gravity()[dofs])
            readings.append(np.array(rows))
        self.set_payload(side, self.empty_payload)
        self._teleport(saved)
        per_kg = readings[1] - readings[0]
        return readings[0] - self.empty_payload * per_kg, per_kg

    def hold(self, side: str, pose: dict[str, float], payload_kg: float, clamp: str, steps: int) -> HoldOutcome:
        """One arm at ``pose``, its servos clamped, loaded with ``payload_kg`` over ``steps`` // 2 and then
        held for ``steps``. Loaded gradually: dropped on at once, the transient alone saturated J2 at
        0.97x its static limit (measured), and a static capacity is what the spec computes."""
        full = {f"{side}_{j}": pose.get(j, 0.0) for j in ARM_JOINTS}
        # Each hold starts from a level base, wherever the last test left it.
        self.place(0.0, 0.0)
        self.go(full, teleport=True)
        self.clamp_arm(side, clamp)
        self.step(steps // 4)
        ramp = steps // 2
        for i in range(1, ramp + 1):
            self.set_payload(side, self.empty_payload + (payload_kg - self.empty_payload) * i / ramp)
            self.step(1)
        self.step(steps)
        reached = self.positions_by_name()
        table = self.rated if clamp == "rated" else self.stall
        # The drive's own torque, not kp * error: measured, a held joint's error runs 2-9% above
        # load / kp at 240 Hz, because PhysX reports a steady joint velocity that the damping term sees.
        drive = as_numpy(self.articulation.get_dof_projected_joint_forces())[0] - self.efforts
        errors, torques, load = {}, {}, {}
        for j in ARM_JOINTS:
            name = f"{side}_{j}"
            errors[j] = abs(full[name] - reached[name])
            torques[j] = float(drive[self.index[name]])
            load[j] = abs(torques[j]) / table[name]
        # Where the commanded pose would put the TCP, given where the chassis actually is.
        position, rotation = self.chassis_pose()
        ideal_q = {**self.robot.ready(), **full, "torso_lift": reached["torso_lift"]}
        tcp = self.robot.poses(ideal_q)[f"{side}_{PAYLOAD_LINK}"][:3, 3]
        expected = position + rotation @ tcp
        sag = float(expected[2] - self.payload_position(side)[2])
        self.set_payload(side, self.empty_payload)
        self.clamp_arm(side, "stall")
        self.go(self.robot.ready(), teleport=True)
        return HoldOutcome(errors, torques, load, sag)

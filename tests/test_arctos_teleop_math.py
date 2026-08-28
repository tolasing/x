"""Unit tests for the Arctos gamepad control law's pure math.

No Isaac Sim, no upstream checkout, no ``pinocchio`` -- ``arctos_teleop_math`` is
``numpy`` only precisely so this file can run on a bare interpreter. That matters
more here than elsewhere: ``arctos_teleop.py`` builds a ``SimulationApp`` at module
scope and cannot be imported by pytest at all, so anything the control law decides
is only testable if it lives in this module.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import arctos_teleop_math as tm  # noqa: E402
from arctos_probe import GripperFrame, level_rotation, topdown_rotation  # noqa: E402


@pytest.fixture(scope="module")
def gripper() -> GripperFrame:
    """The Arctos gripper triad, built from its measured axes.

    Synthetic rather than read off the derived URDF so this file needs no upstream
    checkout: -Y approach and -Z spread are what ``gripper_frame()`` measures, to
    within the 11 degree tilt that comes from the finger midpoint's 7.7 mm
    sideways offset and does not change any conclusion below.
    """
    return GripperFrame(
        np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0]), 0.0407
    )


def rot_x(angle: float) -> np.ndarray:
    return tm.rodrigues_exp(np.array([angle, 0.0, 0.0]))


def rot_z(angle: float) -> np.ndarray:
    return tm.rodrigues_exp(np.array([0.0, 0.0, angle]))


# --------------------------------------------------------------------------
# Rodrigues exp/log -- the two degeneracies are the whole reason these are tested
# --------------------------------------------------------------------------


def test_exp_produces_a_rotation():
    rng = np.random.default_rng(0)
    for _ in range(50):
        rotation = tm.rodrigues_exp(rng.normal(size=3) * 2.0)
        assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-12)


def test_exp_log_round_trip():
    rng = np.random.default_rng(1)
    for _ in range(200):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        # Stay inside (0, pi): outside it, log returns the equivalent short
        # rotation rather than the vector it was handed, which is correct but
        # not a round trip.
        angle = rng.uniform(1e-6, math.pi - 1e-6)
        rotvec = axis * angle
        assert np.allclose(tm.rodrigues_log(tm.rodrigues_exp(rotvec)), rotvec, atol=1e-9)


def test_log_at_zero_is_zero_not_nan():
    """theta -> 0 divides by theta in the closed form; the series must take over."""
    assert np.allclose(tm.rodrigues_log(np.eye(3)), np.zeros(3))
    tiny = tm.rodrigues_exp(np.array([1e-12, -2e-12, 5e-13]))
    result = tm.rodrigues_log(tiny)
    assert np.all(np.isfinite(result))
    assert np.linalg.norm(result) < 1e-10


def test_exp_at_zero_is_identity_not_nan():
    result = tm.rodrigues_exp(np.zeros(3))
    assert np.all(np.isfinite(result))
    assert np.allclose(result, np.eye(3))


def test_log_at_half_turn_recovers_the_axis():
    """theta -> pi makes the antisymmetric part vanish; the symmetric part carries it."""
    for axis in (
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0),
        np.array([1.0, -2.0, 3.0]) / math.sqrt(14.0),
    ):
        rotation = tm.rodrigues_exp(axis * math.pi)
        recovered = tm.rodrigues_log(rotation)
        assert np.all(np.isfinite(recovered))
        assert np.linalg.norm(recovered) == pytest.approx(math.pi, abs=1e-6)
        # +pi*a and -pi*a are the same rotation, so only the line matters.
        assert abs(float(np.dot(recovered / math.pi, axis))) == pytest.approx(
            1.0, abs=1e-6
        )
        assert np.allclose(tm.rodrigues_exp(recovered), rotation, atol=1e-9)


# --------------------------------------------------------------------------
# Command frames
# --------------------------------------------------------------------------


def test_base_frame_passes_the_command_through(gripper):
    linear = np.array([0.3, -0.2, 0.1])
    angular = np.array([0.0, 0.4, -0.5])
    out_linear, out_angular = tm.apply_command_frame(
        linear,
        angular,
        rot_z(1.1),
        "base",
        approach_local=gripper.approach,
        normal_local=gripper.normal,
    )
    assert np.allclose(out_linear, linear)
    assert np.allclose(out_angular, angular)


def test_tool_frame_rotates_both_channels(gripper):
    rotation = rot_z(math.pi / 2)
    linear = np.array([1.0, 0.0, 0.0])
    angular = np.array([1.0, 0.0, 0.0])
    out_linear, out_angular = tm.apply_command_frame(
        linear,
        angular,
        rotation,
        "tool",
        approach_local=gripper.approach,
        normal_local=gripper.normal,
    )
    assert np.allclose(out_linear, rotation @ linear)
    assert np.allclose(out_angular, rotation @ angular)


def test_tool_yaw_rotates_translation_only(gripper):
    """The wrist keeps commanding about the root axes; only the sticks follow."""
    rotation = topdown_rotation(0.0, gripper)
    angular = np.array([0.7, -0.3, 0.2])
    out_linear, out_angular = tm.apply_command_frame(
        np.array([1.0, 0.0, 0.0]),
        angular,
        rotation,
        "tool-yaw",
        approach_local=gripper.approach,
        normal_local=gripper.normal,
    )
    assert np.allclose(out_angular, angular)
    # Heading at yaw 0 is +Y, so stick-forward drives world +Y.
    assert np.allclose(out_linear, [0.0, 1.0, 0.0], atol=1e-9)


def test_tool_yaw_leaves_the_vertical_stick_alone(gripper):
    _, _ = None, None
    out_linear, _ = tm.apply_command_frame(
        np.array([0.0, 0.0, 0.55]),
        np.zeros(3),
        topdown_rotation(1.3, gripper),
        "tool-yaw",
        approach_local=gripper.approach,
        normal_local=gripper.normal,
    )
    assert out_linear[2] == pytest.approx(0.55)
    assert np.allclose(out_linear[:2], 0.0, atol=1e-12)


def test_unknown_frame_raises(gripper):
    with pytest.raises(ValueError, match="unknown command frame"):
        tm.apply_command_frame(
            np.zeros(3),
            np.zeros(3),
            np.eye(3),
            "wrist",
            approach_local=gripper.approach,
            normal_local=gripper.normal,
        )


def test_degenerate_rotation_falls_back_to_base_instead_of_dividing_by_zero(gripper):
    linear = np.array([1.0, 2.0, 3.0])
    out_linear, _ = tm.apply_command_frame(
        linear,
        np.zeros(3),
        np.zeros((3, 3)),
        "tool-yaw",
        approach_local=gripper.approach,
        normal_local=gripper.normal,
    )
    assert np.allclose(out_linear, linear)


# --------------------------------------------------------------------------
# The heading sign -- the single most valuable test in this file
# --------------------------------------------------------------------------


def test_the_two_grasp_poses_agree_on_which_way_is_forward(gripper):
    """The measured sign fix, codified.

    ``topdown_rotation`` reads its heading off ``normal`` (its approach axis is
    vertical), ``level_rotation`` off ``approach``. Raw, those two point in exactly
    OPPOSITE directions -- (0,-1,0) against (0,+1,0) at yaw 0, and (+1,0,0) against
    (-1,0,0) at yaw +90. Without the negation inside ``tool_yaw_heading`` the
    operator's forward flips 180 degrees the instant they pitch the wrist between
    the two, which is the same class of silent mapping break as the B601's measured
    heading collapse.
    """
    for yaw in np.linspace(-math.pi, math.pi, 17):
        top = tm.tool_yaw_heading(
            topdown_rotation(yaw, gripper), gripper.approach, gripper.normal
        )
        level = tm.tool_yaw_heading(
            level_rotation(yaw, gripper), gripper.approach, gripper.normal
        )
        assert top is not None and level is not None
        assert np.allclose(top, level, atol=1e-9), yaw


def test_the_heading_never_flips_while_the_wrist_pitches(gripper):
    """Sweep top-down to level and assert continuity across the branch handover.

    The two branches swap over partway through this sweep, which is exactly where
    a sign error would show up as a discontinuity rather than as a wrong value.
    """
    base = topdown_rotation(0.0, gripper)
    headings = []
    for angle in np.linspace(0.0, math.pi / 2, 25):
        heading = tm.tool_yaw_heading(
            rot_x(angle) @ base, gripper.approach, gripper.normal
        )
        assert heading is not None, angle
        headings.append(heading)
    for previous, current in zip(headings, headings[1:]):
        assert float(np.dot(previous, current)) > 0.99


def test_the_home_yaw_puts_stick_forward_on_world_x(gripper):
    """Why ``--home-yaw`` defaults to -90 degrees rather than being fanned."""
    out_linear, _ = tm.apply_command_frame(
        np.array([1.0, 0.0, 0.0]),
        np.zeros(3),
        topdown_rotation(-math.pi / 2, gripper),
        "tool-yaw",
        approach_local=gripper.approach,
        normal_local=gripper.normal,
    )
    assert np.allclose(out_linear, [1.0, 0.0, 0.0], atol=1e-9)


# --------------------------------------------------------------------------
# The leashes
# --------------------------------------------------------------------------


def test_translation_leash_is_inert_while_the_arm_keeps_up():
    target = np.array([0.10, 0.02, 0.03])
    measured = np.array([0.09, 0.02, 0.03])
    leashed, lead = tm.leash_translation(target, measured, 0.12)
    assert np.allclose(leashed, target)
    assert lead == pytest.approx(0.01)


def test_translation_leash_caps_a_runaway_exactly():
    measured = np.array([0.0, 0.0, 1.0])
    target = measured + np.array([3.0, 4.0, 0.0])  # 5 m of lead
    leashed, lead = tm.leash_translation(target, measured, 0.12)
    assert lead == pytest.approx(0.12)
    assert float(np.linalg.norm(leashed - measured)) == pytest.approx(0.12)
    # Direction preserved: the operator still steers where they pushed.
    assert np.allclose(leashed - measured, np.array([0.6, 0.8, 0.0]) * 0.12)


def test_rotation_leash_caps_a_runaway_exactly():
    measured = rot_z(0.2)
    target = rot_z(0.2 + 1.4)
    leashed, lead = tm.leash_rotation(target, measured, 0.12)
    assert lead == pytest.approx(0.12)
    residual = tm.rodrigues_log(leashed @ measured.T)
    assert float(np.linalg.norm(residual)) == pytest.approx(0.12, abs=1e-9)


def test_rotation_leash_caps_a_half_turn_rather_than_wrapping():
    """A 180 degree lead is the case that makes a naive log return garbage."""
    measured = np.eye(3)
    target = tm.rodrigues_exp(np.array([0.0, 0.0, math.pi]))
    leashed, lead = tm.leash_rotation(target, measured, 0.12)
    assert lead == pytest.approx(0.12)
    assert np.all(np.isfinite(leashed))
    assert float(np.linalg.norm(tm.rodrigues_log(leashed))) == pytest.approx(0.12, abs=1e-9)


@pytest.mark.parametrize("leash", [tm.leash_translation, tm.leash_rotation])
def test_a_non_positive_leash_is_rejected(leash):
    first = np.zeros(3) if leash is tm.leash_translation else np.eye(3)
    second = np.zeros(3) if leash is tm.leash_translation else np.eye(3)
    with pytest.raises(ValueError, match="must be positive"):
        leash(first, second, 0.0)


# --------------------------------------------------------------------------
# The bench floor
# --------------------------------------------------------------------------


def test_floor_clamp_lifts_a_target_below_it():
    clamped, engaged = tm.clamp_above_floor(np.array([0.1, 0.2, 0.03]), 0.08)
    assert engaged
    assert clamped[2] == pytest.approx(0.08)
    assert np.allclose(clamped[:2], [0.1, 0.2])


def test_floor_clamp_is_inert_above_it():
    clamped, engaged = tm.clamp_above_floor(np.array([0.1, 0.2, 0.5]), 0.08)
    assert not engaged
    assert clamped[2] == pytest.approx(0.5)


def test_floor_clamp_does_not_fire_exactly_on_the_floor():
    _, engaged = tm.clamp_above_floor(np.array([0.0, 0.0, 0.08]), 0.08)
    assert not engaged


def test_orientation_floor_hits_the_measured_endpoints(gripper):
    topdown = tm.orientation_floor(
        topdown_rotation(0.0, gripper), gripper.approach, topdown_floor=0.08
    )
    level = tm.orientation_floor(
        level_rotation(0.0, gripper), gripper.approach, topdown_floor=0.08
    )
    assert topdown == pytest.approx(0.08)
    assert level == pytest.approx(tm.LEVEL_SAFE_HEIGHT_M)


def test_orientation_floor_rises_monotonically_as_the_wrist_levels(gripper):
    base = topdown_rotation(0.0, gripper)
    floors = [
        tm.orientation_floor(rot_x(angle) @ base, gripper.approach, topdown_floor=0.08)
        for angle in np.linspace(0.0, math.pi / 2, 20)
    ]
    assert all(later >= earlier - 1e-12 for earlier, later in zip(floors, floors[1:]))
    assert floors[0] == pytest.approx(0.08)
    assert floors[-1] == pytest.approx(tm.LEVEL_SAFE_HEIGHT_M)


def test_a_wrist_pointing_up_gets_the_level_floor_not_a_negative_one(gripper):
    """The alignment clamp: pointing away from the bench must not lower the floor."""
    upward = rot_x(math.pi) @ topdown_rotation(0.0, gripper)
    assert tm.orientation_floor(
        upward, gripper.approach, topdown_floor=0.08
    ) == pytest.approx(tm.LEVEL_SAFE_HEIGHT_M)


# --------------------------------------------------------------------------
# The tool point -- "the control should target the eef"
# --------------------------------------------------------------------------


def test_tcp_offset_is_the_finger_midpoint(gripper):
    offset = tm.tcp_offset_vector(gripper)
    assert float(np.linalg.norm(offset)) == pytest.approx(gripper.offset)
    assert np.allclose(offset / np.linalg.norm(offset), gripper.approach)


def test_tool_and_tcp_round_trip(gripper):
    offset = tm.tcp_offset_vector(gripper)
    rotation = topdown_rotation(0.7, gripper)
    tcp = np.array([0.20, -0.05, 1.10])
    tool = tm.tool_from_tcp(rotation, tcp, offset)
    assert np.allclose(tm.tcp_from_tool(rotation, tool, offset), tcp, atol=1e-12)


def test_targeting_the_fingers_puts_the_tool_frame_that_far_back(gripper):
    """Aiming the tool frame at the workpiece is the B601's measured 42 mm miss."""
    offset = tm.tcp_offset_vector(gripper)
    rotation = topdown_rotation(0.0, gripper)
    tcp = np.array([0.20, 0.0, 1.10])
    tool = tm.tool_from_tcp(rotation, tcp, offset)
    separation = float(np.linalg.norm(tool - tcp))
    assert separation == pytest.approx(gripper.offset)
    # Top-down: the fingers point straight down, so the tool frame sits ABOVE the
    # commanded grasp point by the full offset -- it does not shift sideways.
    assert tool[2] == pytest.approx(tcp[2] + gripper.offset)
    assert np.allclose(tool[:2], tcp[:2], atol=1e-9)


# --------------------------------------------------------------------------
# The jaws
# --------------------------------------------------------------------------


def test_jaw_targets_are_symmetric_and_inside_the_authored_travel():
    for closed in (True, False):
        first, second = tm.jaw_targets(closed)
        assert first == second
        assert 0.0 <= first <= tm.JAW_TRAVEL_M
    assert tm.jaw_targets(True)[0] < tm.jaw_targets(False)[0]


def test_jaw_endpoints_keep_a_margin_off_the_authored_limits():
    """Commanding a drive exactly onto a joint limit fights the limit constraint."""
    assert tm.JAW_CLOSED_M > 0.0
    assert tm.JAW_OPEN_M < tm.JAW_TRAVEL_M


def test_b601_gripper_constants_do_not_fit_this_joint():
    """Codifies why ``vr_teleop_math.gripper_from_trigger()`` must not be reused.

    Its 0.07 m open position is a B601 finger position on a joint whose upper
    limit is 0.0715 m. PhysX would clamp it silently against this 0.015 m jaw and
    the symptom would read as "the gripper never opens".
    """
    b601_open_position = 0.07
    assert b601_open_position > tm.JAW_TRAVEL_M * 4.0, (
        "the B601's gripper constants are over 4x this jaw's entire travel; "
        "do not reuse gripper_from_trigger() here"
    )

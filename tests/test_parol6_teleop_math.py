"""Unit tests for the PAROL6 gamepad control law's pure math.

No Isaac Sim, no upstream checkout, no ``pinocchio`` -- ``parol6_teleop_math`` is
``numpy`` only precisely so this file can run on a bare interpreter. That matters
more here than elsewhere: ``parol6_teleop.py`` builds a ``SimulationApp`` at module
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

import parol6_teleop_math as tm  # noqa: E402
from parol6_probe import FlangeFrame, level_rotation, topdown_rotation  # noqa: E402


@pytest.fixture(scope="module")
def flange() -> FlangeFrame:
    """The PAROL6 flange triad, built from its derived axes.

    Synthetic rather than read off the derived URDF so this file needs no upstream
    checkout, but these are exactly what ``flange_frame()`` derives: approach along
    local -Z (joint6's own rotation axis, agreeing with the direction L6's mass
    lies), reference axis +X, and a **zero** tool offset because there is no tool.
    """
    return FlangeFrame(np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]), 0.0)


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


def test_base_frame_passes_the_command_through(flange):
    linear = np.array([0.3, -0.2, 0.1])
    angular = np.array([0.0, 0.4, -0.5])
    out_linear, out_angular = tm.apply_command_frame(
        linear,
        angular,
        rot_z(1.1),
        "base",
        approach_local=flange.approach,
        normal_local=flange.normal,
    )
    assert np.allclose(out_linear, linear)
    assert np.allclose(out_angular, angular)


def test_tool_frame_rotates_both_channels(flange):
    rotation = rot_z(math.pi / 2)
    linear = np.array([1.0, 0.0, 0.0])
    angular = np.array([1.0, 0.0, 0.0])
    out_linear, out_angular = tm.apply_command_frame(
        linear,
        angular,
        rotation,
        "tool",
        approach_local=flange.approach,
        normal_local=flange.normal,
    )
    assert np.allclose(out_linear, rotation @ linear)
    assert np.allclose(out_angular, rotation @ angular)


def test_tool_yaw_rotates_translation_only(flange):
    """The wrist keeps commanding about the root axes; only the sticks follow."""
    rotation = topdown_rotation(0.0, flange)
    angular = np.array([0.7, -0.3, 0.2])
    out_linear, out_angular = tm.apply_command_frame(
        np.array([1.0, 0.0, 0.0]),
        angular,
        rotation,
        "tool-yaw",
        approach_local=flange.approach,
        normal_local=flange.normal,
    )
    assert np.allclose(out_angular, angular)
    # Heading at yaw 0 is +Y, so stick-forward drives world +Y.
    assert np.allclose(out_linear, [0.0, 1.0, 0.0], atol=1e-9)


def test_tool_yaw_leaves_the_vertical_stick_alone(flange):
    _, _ = None, None
    out_linear, _ = tm.apply_command_frame(
        np.array([0.0, 0.0, 0.55]),
        np.zeros(3),
        topdown_rotation(1.3, flange),
        "tool-yaw",
        approach_local=flange.approach,
        normal_local=flange.normal,
    )
    assert out_linear[2] == pytest.approx(0.55)
    assert np.allclose(out_linear[:2], 0.0, atol=1e-12)


def test_unknown_frame_raises(flange):
    with pytest.raises(ValueError, match="unknown command frame"):
        tm.apply_command_frame(
            np.zeros(3),
            np.zeros(3),
            np.eye(3),
            "wrist",
            approach_local=flange.approach,
            normal_local=flange.normal,
        )


def test_degenerate_rotation_falls_back_to_base_instead_of_dividing_by_zero(flange):
    linear = np.array([1.0, 2.0, 3.0])
    out_linear, _ = tm.apply_command_frame(
        linear,
        np.zeros(3),
        np.zeros((3, 3)),
        "tool-yaw",
        approach_local=flange.approach,
        normal_local=flange.normal,
    )
    assert np.allclose(out_linear, linear)


# --------------------------------------------------------------------------
# The heading sign -- the single most valuable test in this file
# --------------------------------------------------------------------------


def test_the_two_grasp_poses_agree_on_which_way_is_forward(flange):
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
            topdown_rotation(yaw, flange), flange.approach, flange.normal
        )
        level = tm.tool_yaw_heading(
            level_rotation(yaw, flange), flange.approach, flange.normal
        )
        assert top is not None and level is not None
        assert np.allclose(top, level, atol=1e-9), yaw


def test_the_heading_never_flips_while_the_wrist_pitches(flange):
    """Sweep top-down to level and assert continuity across the branch handover.

    The two branches swap over partway through this sweep, which is exactly where
    a sign error would show up as a discontinuity rather than as a wrong value.
    """
    base = topdown_rotation(0.0, flange)
    headings = []
    for angle in np.linspace(0.0, math.pi / 2, 25):
        heading = tm.tool_yaw_heading(
            rot_x(angle) @ base, flange.approach, flange.normal
        )
        assert heading is not None, angle
        headings.append(heading)
    for previous, current in zip(headings, headings[1:]):
        assert float(np.dot(previous, current)) > 0.99


def test_the_home_yaw_puts_stick_forward_on_world_x(flange):
    """Why ``--home-yaw`` defaults to -90 degrees rather than being fanned."""
    out_linear, _ = tm.apply_command_frame(
        np.array([1.0, 0.0, 0.0]),
        np.zeros(3),
        topdown_rotation(-math.pi / 2, flange),
        "tool-yaw",
        approach_local=flange.approach,
        normal_local=flange.normal,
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


def test_orientation_floor_hits_the_measured_endpoints(flange):
    topdown = tm.orientation_floor(topdown_rotation(0.0, flange), flange.approach)
    level = tm.orientation_floor(level_rotation(0.0, flange), flange.approach)
    assert topdown == pytest.approx(tm.TOPDOWN_FLOOR_M)
    assert level == pytest.approx(tm.LEVEL_FLOOR_M)


def test_the_floor_FALLS_as_the_wrist_levels_unlike_the_arctos(flange):
    """The interpolation runs the OPPOSITE way from the Arctos's, by measurement.

    There, level was the higher floor (0.200 m against 0.080) because a horizontal
    approach drove the arm's own elbow through the table. Measured on this arm's
    composed scene, level tracks cleanly to 0.040 m while top-down bottoms out at
    0.080 -- so the floor falls rather than rises. Porting that arm's constants
    across would have banned exactly the poses this one is best at, which is why
    the direction is asserted rather than left implicit.
    """
    base = topdown_rotation(0.0, flange)
    floors = [
        tm.orientation_floor(rot_x(angle) @ base, flange.approach)
        for angle in np.linspace(0.0, math.pi / 2, 20)
    ]
    assert all(later <= earlier + 1e-12 for earlier, later in zip(floors, floors[1:]))
    assert floors[0] == pytest.approx(tm.TOPDOWN_FLOOR_M)
    assert floors[-1] == pytest.approx(tm.LEVEL_FLOOR_M)
    assert tm.LEVEL_FLOOR_M < tm.TOPDOWN_FLOOR_M


def test_a_wrist_pointing_up_gets_the_level_floor_not_a_negative_one(flange):
    """The alignment clamp: pointing away from the bench must not move the floor."""
    upward = rot_x(math.pi) @ topdown_rotation(0.0, flange)
    assert tm.orientation_floor(upward, flange.approach) == pytest.approx(tm.LEVEL_FLOOR_M)


# --------------------------------------------------------------------------
# The tool point -- "the control should target the eef"
# --------------------------------------------------------------------------


def test_the_tool_offset_is_zero_because_there_is_no_tool(flange):
    """The seam, asserted as a seam. See ``tcp_offset_vector``'s docstring.

    On the B601 this vector is 0.042 m and skipping it put the jaws past the
    connector so they closed on air. Here it is exactly zero, so the tool point and
    the tool frame coincide -- and this test is what would fail loudly if the
    SSG-48 were grafted on without ``flange_frame()`` being taught its offset.
    """
    offset = tm.tcp_offset_vector(flange)
    assert float(np.linalg.norm(offset)) == pytest.approx(0.0)


def test_tool_and_tcp_round_trip(flange):
    offset = tm.tcp_offset_vector(flange)
    rotation = topdown_rotation(0.7, flange)
    tcp = np.array([0.20, -0.05, 1.10])
    tool = tm.tool_from_tcp(rotation, tcp, offset)
    assert np.allclose(tm.tcp_from_tool(rotation, tool, offset), tcp, atol=1e-12)


def test_the_round_trip_still_holds_for_a_hypothetical_grafted_tool(flange):
    """The offset machinery must be correct BEFORE a tool makes it load-bearing.

    A zero vector round-trips through any transform, so the tests above cannot
    distinguish working code from a no-op. This one feeds a non-zero offset of the
    size an SSG-48 would have and checks the geometry the B601 got wrong: aiming
    the tool frame at the workpiece leaves the tool point that far past it.
    """
    grafted = FlangeFrame(flange.approach, flange.spread, 0.10)
    offset = tm.tcp_offset_vector(grafted)
    assert float(np.linalg.norm(offset)) == pytest.approx(0.10)
    rotation = topdown_rotation(0.0, grafted)
    tcp = np.array([0.20, 0.0, 1.10])
    tool = tm.tool_from_tcp(rotation, tcp, offset)
    assert np.allclose(tm.tcp_from_tool(rotation, tool, offset), tcp, atol=1e-12)
    # Top-down: the tool would point straight down, so the flange sits ABOVE the
    # commanded grasp point by the full offset and does not shift sideways.
    assert tool[2] == pytest.approx(tcp[2] + 0.10)
    assert np.allclose(tool[:2], tcp[:2], atol=1e-9)


# --------------------------------------------------------------------------
# Frame continuity -- the test that should have existed before anyone drove it
# --------------------------------------------------------------------------


def _pitch_sweep(flange, degrees):
    """The home rotation, pitched about base Y. One CONTINUOUS path."""
    base = topdown_rotation(math.radians(-90.0), flange)
    for d in degrees:
        yield d, rot_y(math.radians(d)) @ base


def rot_y(angle: float) -> np.ndarray:
    return tm.rodrigues_exp(np.array([0.0, angle, 0.0]))


def test_tool_yaw_heading_flips_during_a_pitch_sweep(flange):
    """Codifies the bug rather than pretending it is fixed.

    Found by driving the arm: the D-pad pitches the wrist and at 45 degrees the
    stick frame reverses, so forward becomes backward mid-motion. The cause is
    structural -- ``approach`` and ``normal`` are orthogonal in 3D, so their
    horizontal projections are anti-parallel in a pitch sweep, and a branch switch
    between them cannot be made continuous by any fixed sign.

    The ORIGINAL test compared ``topdown_rotation(roll)`` against
    ``level_rotation(roll)`` -- two different rotations that happen to agree -- and
    passed while the arm was unusable. This one sweeps a single continuous path,
    which is the only thing that can catch it.

    Asserted as still-broken so that ``tool-yaw`` cannot quietly become the default
    again. If someone fixes it, this test fails and should be inverted.
    """
    headings = [
        tm.tool_yaw_heading(rotation, flange.approach, flange.normal)
        for _, rotation in _pitch_sweep(flange, range(0, 95, 5))
    ]
    flips = [
        i for i in range(1, len(headings)) if float(headings[i] @ headings[i - 1]) < 0.0
    ]
    assert flips, "tool-yaw no longer flips -- invert this test and reconsider the default"


def test_polar_heading_cannot_flip_during_a_pitch_sweep(flange):
    """The property the polar frame exists for, asserted on the same sweep.

    Polar takes its heading from the tool's POSITION about the base, so a wrist
    rotation cannot touch it. Here the position is held fixed while the orientation
    sweeps through the whole range that breaks tool-yaw.
    """
    position = np.array([0.18, 0.0, 0.15])
    headings = []
    for _, rotation in _pitch_sweep(flange, range(0, 95, 5)):
        linear, _ = tm.apply_command_frame(
            np.array([1.0, 0.0, 0.0]),
            np.zeros(3),
            rotation,
            "polar",
            approach_local=flange.approach,
            normal_local=flange.normal,
            tool_position_local=position,
        )
        headings.append(linear)
    for earlier, later in zip(headings, headings[1:]):
        assert float(earlier @ later) > 0.99, "the polar frame moved under a pure rotation"


def test_polar_swings_around_the_base_and_holds_radius(flange):
    """Sideways stick must go tangentially, not outward.

    The measured failure it fixes: a Cartesian +Y push from radius 0.227 m reached
    0.348 m against a 0.3565 m limit within 0.25 m of stick, and left the work zone.
    """
    position = np.array([0.18, 0.0, 0.10])
    sideways, _ = tm.apply_command_frame(
        np.array([0.0, 1.0, 0.0]),
        np.zeros(3),
        topdown_rotation(0.0, flange),
        "polar",
        approach_local=flange.approach,
        normal_local=flange.normal,
        tool_position_local=position,
    )
    radial = position[:2] / np.linalg.norm(position[:2])
    assert abs(float(sideways[:2] @ radial)) < 1e-9, "sideways has a radial component"
    assert float(np.linalg.norm(sideways[:2])) == pytest.approx(1.0)


def test_polar_forward_is_radially_outward(flange):
    position = np.array([0.0, 0.18, 0.10])  # tool at 90 degrees round the base
    forward, _ = tm.apply_command_frame(
        np.array([1.0, 0.0, 0.0]),
        np.zeros(3),
        topdown_rotation(0.0, flange),
        "polar",
        approach_local=flange.approach,
        normal_local=flange.normal,
        tool_position_local=position,
    )
    # Straight out along the tool's own azimuth, which here is +Y.
    assert np.allclose(forward, [0.0, 1.0, 0.0], atol=1e-9)


def test_polar_on_the_base_axis_falls_back_instead_of_dividing_by_zero(flange):
    assert tm.polar_heading(np.array([0.0, 0.0, 0.2])) is None
    linear, angular = tm.apply_command_frame(
        np.array([1.0, 0.0, 0.0]),
        np.zeros(3),
        topdown_rotation(0.0, flange),
        "polar",
        approach_local=flange.approach,
        normal_local=flange.normal,
        tool_position_local=np.array([0.0, 0.0, 0.2]),
    )
    assert np.allclose(linear, [1.0, 0.0, 0.0])


def test_polar_without_a_position_is_rejected(flange):
    with pytest.raises(ValueError, match="tool_position_local"):
        tm.apply_command_frame(
            np.array([1.0, 0.0, 0.0]),
            np.zeros(3),
            topdown_rotation(0.0, flange),
            "polar",
            approach_local=flange.approach,
            normal_local=flange.normal,
        )

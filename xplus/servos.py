"""The servos the spec weighs, its servo configurations, and the numbers it reports for each.
Every figure cites the spec (SO101_Plus_Design.md) or the datasheet it cites; nothing here starts Isaac Sim."""

from __future__ import annotations

import math
from dataclasses import dataclass

KGCM_TO_NM = 0.0980665
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
# The spec numbers its joints J1..J5 and "Gripper"; the check reports them the same way.
SPEC_JOINT = dict(zip(ARM_JOINTS, ("J1", "J2", "J3", "J4", "J5", "Gripper")))
# The springs act on J2 and J3 only (section 2).
SPRUNG_JOINTS = ("shoulder_lift", "elbow_flex")


@dataclass(frozen=True)
class Servo:
    name: str
    stall_kgcm: float
    rated_kgcm: float
    mass_kg: float
    # (long, wide, tall) in metres; tall is along the output shaft.
    size_m: tuple[float, float, float]
    color: tuple[float, float, float]

    @property
    def stall_nm(self) -> float:
        return self.stall_kgcm * KGCM_TO_NM

    @property
    def rated_nm(self) -> float:
        return self.rated_kgcm * KGCM_TO_NM


_STS = (0.1, 0.1, 0.1)
_RSBL = (0.55, 0.58, 0.62)
_XM = (0.18, 0.18, 0.22)
SERVOS = {
    servo.name: servo
    for servo in (
        # Section 2.2 and core-electronics.com.au/feetech-sts3215-smart-servo.html: the stock 7.4 V part.
        Servo("STS3215-C001", 19.5, 6.5, 0.055, (0.0452, 0.0247, 0.035), _STS),
        # aifitlab.com/products/feetech-sts3215-servo-motor: the 12 V part.
        Servo("STS3215-C018", 30.0, 10.0, 0.055, (0.0452, 0.0247, 0.035), _STS),
        # evelta.com/sts3250-12v-50kg-...: same case and bus as the STS3215.
        Servo("STS3250", 50.0, 16.0, 0.0745, (0.0452, 0.0247, 0.035), _STS),
        # waveshare.com/rsbl45-24.htm. Rated is an ESTIMATE from the spec-identical Feetech SM45BL.
        Servo("RSBL45-24", 45.0, 15.0, 0.100, (0.0465, 0.0285, 0.034), _RSBL),
        # hubtronics.in/rsbl85-24-servo-motor. Rated is an ESTIMATE from the Feetech SM8524BL at 24 V.
        Servo("RSBL85-24", 85.0, 28.0, 0.215, (0.062, 0.034, 0.047), _RSBL),
        # emanual.robotis.com/docs/en/dxl/x/xm430-w350: 4.1 N*m stall at 12 V; rated = stall / 3 (spec's ESTIMATE).
        Servo("XM430-W350", 41.8, 41.8 / 3.0, 0.082, (0.0465, 0.0285, 0.034), _XM),
        # emanual.robotis.com/docs/en/dxl/x/xm540-w270: 10.6 N*m stall at 12 V; rated = stall / 3 (ESTIMATE).
        Servo("XM540-W270", 108.0, 108.0 / 3.0, 0.165, (0.0585, 0.0335, 0.044), _XM),
    )
}


@dataclass(frozen=True)
class Config:
    name: str
    title: str
    servos: tuple[str, str, str, str, str, str]  # in ARM_JOINTS order
    spring: float  # fraction of the arm's own weight the J2/J3 springs cancel


_C018 = "STS3215-C018"
CONFIGS = {
    config.name: config
    for config in (
        # Section 7.1's baseline: the SO-101 as sold, no springs.
        Config("stock", "SO-101 stock (C001, 7.4 V)", ("STS3215-C001",) * 6, 0.0),
        # Section 7.2, springs at 90%, in the table's order.
        Config("current", "Current design", (_C018, "RSBL85-24", "RSBL45-24", _C018, _C018, _C018), 0.9),
        Config(
            "j1rsbl45_j4sts3250",
            "J1 RSBL45, J4 STS3250",
            ("RSBL45-24", "RSBL85-24", "RSBL45-24", "STS3250", _C018, _C018),
            0.9,
        ),
        Config(
            "j1j4_xm430",
            "J1 XM430, J4 XM430",
            ("XM430-W350", "RSBL85-24", "RSBL45-24", "XM430-W350", _C018, _C018),
            0.9,
        ),
        Config(
            "j1j4_rsbl45",
            "J1 RSBL45, J4 RSBL45",
            ("RSBL45-24", "RSBL85-24", "RSBL45-24", "RSBL45-24", _C018, _C018),
            0.9,
        ),
        Config(
            "j3rsbl85_j4sts3250",
            "J3 -> RSBL85, J4 STS3250",
            (_C018, "RSBL85-24", "RSBL85-24", "STS3250", _C018, _C018),
            0.9,
        ),
        Config(
            "all_dynamixel",
            "All Dynamixel",
            ("XM430-W350", "XM540-W270", "XM540-W270", "XM430-W350", "XM430-W350", "XM430-W350"),
            0.9,
        ),
    )
}
# The screenshot's fourth row, and the one the user asked about first.
DEFAULT_CONFIG = "j3rsbl85_j4sts3250"


@dataclass(frozen=True)
class SpecResult:
    continuous_kg: float
    limit: str  # J1..J5
    brief_kg: float
    hold_sag_mm: float  # TCP sag holding 500 g at full extension; inf: the arm drops


# What the spec's MuJoCo model reported (section 7.1 for stock, 7.2 for the rest), for comparison only.
SPEC_RESULTS = {
    "stock": SpecResult(0.00, "J2", 0.22, math.inf),
    "current": SpecResult(0.58, "J3", 1.78, 10.0),
    "j1rsbl45_j4sts3250": SpecResult(0.58, "J3", 1.78, 9.6),
    "j1j4_xm430": SpecResult(0.58, "J3", 1.78, 9.8),
    "j1j4_rsbl45": SpecResult(0.58, "J3", 1.78, 9.7),
    "j3rsbl85_j4sts3250": SpecResult(0.67, "J2", 2.09, 7.9),
    "all_dynamixel": SpecResult(0.86, "J2", 2.67, 6.5),
}

# Section 7's servo loop: PD, full stall torque at 3 degrees of error, damping ratio ~0.7.
STALL_AT_ERROR_RAD = math.radians(3.0)
DAMPING_RATIO = 0.7


def servo_for(config: Config, joint: str) -> Servo:
    return SERVOS[config.servos[ARM_JOINTS.index(joint)]]


def stiffness_nm_per_rad(servo: Servo) -> float:
    return servo.stall_nm / STALL_AT_ERROR_RAD

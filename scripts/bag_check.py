"""Is a recorded Kosha episode what SPEC §11 says? Topics, counts and rates in sim time, monotonic stamps, nothing
dropped, /odom recomputed from the logged ticks, and wheel odometry against ground truth. Exit 1 on any FAIL. Needs
rosbags only, not Isaac Sim.

    isaacpy scripts/bag_check.py datasets/kosha/episode_20261214_171402     # or several; default: the newest
"""

from __future__ import annotations

import argparse
import fnmatch
import math
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kosha.drive import WheelOdometry  # noqa: E402
from kosha.recorder import EPISODES_DIR  # noqa: E402

# The least rate [Hz] each topic must hold (§11.1). The sim writes IMUs at its physics rate, the rest at fixed
# divisions of its 60 Hz control tick, so these hold in sim time whatever the wall-clock rate was.
MIN_RATE_HZ = {
    "/livox/lidar": 10.0,
    "/livox/imu": 200.0,
    "/imu/base": 200.0,
    "/cam/*/image/compressed": 30.0,
    "/cam/*/camera_info": 30.0,
    "/cam/front/depth": 30.0,
    "/joint_states": 50.0,
    "/wheel_ticks": 50.0,
    "/odom": 50.0,
    "/gt/odom": 50.0,
    "/cmd_vel": 50.0,
    "/tf": 50.0,
}
ONCE = ("/tf_static", "/robot_description")
ALWAYS = ("/joint_states", "/wheel_ticks", "/odom", "/gt/odom", "/cmd_vel", "/tf", *ONCE)
ALL_SENSORS = {"lidar": True, "imus": ["base", "livox"], "cameras": ["front", "left", "right", "rear"]}  # §11.1
RATE_TOL = 0.03
ODOM_DRIFT = 0.02  # end position error per metre travelled (§5.4)
ODOM_YAW_DEG = 3.0  # end heading error round the §5.4 square ...
ODOM_YAW_PER_TURN = 0.03  # ... or this share of all the turning, if more: the sim's scrub depends on the turn rate
# (drive.SIM_EFFECTIVE_TRACK_M), so one calibrated track is good to about 3% of the turning.
RECOMPUTE_TOL = 1e-9  # [m, rad] /odom against the same odometry rerun from /wheel_ticks and calibration.yaml
MIN_PATH_M = 1.0  # shorter episodes report drift but do not judge it


def required_rate(topic: str) -> float | None:
    for pattern, hz in MIN_RATE_HZ.items():
        if fnmatch.fnmatchcase(topic, pattern):
            return hz
    return None


def yaw_of(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def relative(poses: np.ndarray) -> np.ndarray:
    """(x, y, yaw) rows re-expressed in the first row's frame."""
    x0, y0, yaw0 = poses[0]
    c, s = math.cos(-yaw0), math.sin(-yaw0)
    dx, dy = poses[:, 0] - x0, poses[:, 1] - y0
    yaw = np.arctan2(np.sin(poses[:, 2] - yaw0), np.cos(poses[:, 2] - yaw0))
    return np.stack([c * dx - s * dy, s * dx + c * dy, yaw], axis=1)


def expected_topics(sensors: dict) -> set[str]:
    """What the episode must hold: §11.1's always-on topics plus those of the sensors it was recorded with."""
    topics = set(ALWAYS)
    if sensors.get("lidar"):
        topics.add("/livox/lidar")
    topics |= {"/imu/base" if name == "base" else f"/{name}/imu" for name in sensors.get("imus", [])}
    for name in sensors.get("cameras", []):
        topics |= {f"/cam/{name}/image/compressed", f"/cam/{name}/camera_info"}
        if name == "front":
            topics.add("/cam/front/depth")
    return topics


def check_episode(episode: Path) -> list[str]:
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore

    failures: list[str] = []

    def check(ok: bool, msg: str) -> None:
        print(("PASS: " if ok else "FAIL: ") + msg)
        if not ok:
            failures.append(msg)

    print(f"[kosha] {episode}")
    calibration = yaml.safe_load((episode / "calibration.yaml").read_text())
    check(calibration.get("dropped", 0) == 0, f"recorder dropped {calibration.get('dropped', 0)} messages")
    stamps: dict[str, list[int]] = {}
    headers: dict[str, list[int]] = {}
    odom, gt, ticks = [], [], []
    with AnyReader([episode / "bag"], default_typestore=get_typestore(Stores.ROS2_JAZZY)) as reader:
        types = {c.topic: c.msgtype for c in reader.connections}
        for connection, timestamp, raw in reader.messages():
            topic = connection.topic
            stamps.setdefault(topic, []).append(timestamp)
            if topic == "/wheel_ticks":
                ticks.append(tuple(int(c) for c in reader.deserialize(raw, connection.msgtype).data))
            if topic in ("/odom", "/gt/odom") or topic.startswith("/livox/") or topic.startswith("/cam/"):
                message = reader.deserialize(raw, connection.msgtype)
                headers.setdefault(topic, []).append(
                    message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
                )
                if topic in ("/odom", "/gt/odom"):
                    p, q = message.pose.pose.position, message.pose.pose.orientation
                    (odom if topic == "/odom" else gt).append((p.x, p.y, yaw_of(q)))
    duration = (max(max(v) for v in stamps.values()) - min(min(v) for v in stamps.values())) / 1e9
    print(f"       {len(stamps)} topics over {duration:.1f} s of sim time")
    sensors = calibration.get("sensors", ALL_SENSORS)  # episodes from before the key had every sensor on
    expected = expected_topics(sensors)
    missing = sorted(expected - {topic for topic, times in stamps.items() if times})
    check(not missing, f"every topic of §11.1 for {sensors} is there" + (f"; missing {missing}" if missing else ""))
    for topic in sorted(types):
        times = np.array(stamps.get(topic, []), dtype=np.int64)
        line = f"{topic:34s} {types[topic]:32s} {len(times):6d} msgs"
        if not len(times) and topic not in expected:
            print(f"       {line} (its sensor was off)")
            continue
        if topic in ONCE:
            check(len(times) == 1, f"{line}, once")
            continue
        want = required_rate(topic)
        rate = (len(times) - 1) / ((times[-1] - times[0]) / 1e9) if len(times) > 1 and times[-1] > times[0] else 0.0
        if want is None:
            print(f"       {line} at {rate:.1f} Hz (no requirement)")
            continue
        check(rate >= want * (1 - RATE_TOL), f"{line} at {rate:.1f} Hz (want >= {want:g})")
        if topic in headers:
            h = np.array(headers[topic], dtype=np.int64)
            check(
                bool(np.all(np.diff(h) > 0)) and bool(np.all(h == times)), f"{topic} header stamps increase, = log time"
            )
    check_recompute(calibration.get("odometry"), ticks, odom, check)
    if len(odom) > 1 and len(gt) == len(odom):
        o, g = relative(np.array(odom)), relative(np.array(gt))
        path = float(np.sum(np.linalg.norm(np.diff(g[:, :2], axis=0), axis=1)))
        err = float(np.linalg.norm(o[-1, :2] - g[-1, :2]))
        yaw_err = math.degrees(abs(math.atan2(math.sin(o[-1, 2] - g[-1, 2]), math.cos(o[-1, 2] - g[-1, 2]))))
        turned = math.degrees(float(np.sum(np.abs(np.diff(np.unwrap(g[:, 2]))))))
        msg = (
            f"wheel odometry over {path:.2f} m and {turned:.0f} deg of turning: ends {100 * err:.1f} cm "
            f"({100 * err / max(path, 1e-9):.2f}%/m) and {yaw_err:.2f} deg off /gt/odom"
        )
        if path < MIN_PATH_M:
            print(f"       {msg} (too short to judge)")
        else:
            yaw_budget = max(ODOM_YAW_DEG, ODOM_YAW_PER_TURN * turned)
            check(err / path <= ODOM_DRIFT and yaw_err <= yaw_budget, f"{msg} (want <= 2%/m, <= {yaw_budget:.1f} deg)")
    else:
        check(False, f"/odom ({len(odom)}) and /gt/odom ({len(gt)}) should pair up one to one")
    return failures


def check_recompute(calibration: dict | None, ticks: list, odom: list, check) -> None:
    """§11.3: /odom is the logged ticks integrated with the radius, track and counts the episode's calibration.yaml
    keeps, so anyone can rerun it offline (or with another track)."""
    if not calibration or calibration.get("start_ticks") is None:
        check(False, "calibration.yaml has no odometry block (wheel radius, track, counts, start ticks)")
        return
    if len(ticks) != len(odom):
        check(False, f"/wheel_ticks ({len(ticks)}) and /odom ({len(odom)}) should pair up one to one")
        return
    rerun = WheelOdometry(calibration["counts_per_rev"], calibration["track_m"], calibration["wheel_radius_m"])
    rerun.reset(*calibration["start_ticks"])
    worst = 0.0
    for (left, right), (x, y, yaw) in zip(ticks, odom, strict=True):
        s = rerun.update(left, right, 1.0)
        worst = max(worst, abs(s.x - x), abs(s.y - y), abs(math.remainder(s.yaw - yaw, 2 * math.pi)))
    check(
        worst <= RECOMPUTE_TOL,
        f"/odom = the {len(ticks)} logged ticks rerun with track {calibration['track_m']} m, radius "
        f"{calibration['wheel_radius_m']} m, {calibration['counts_per_rev']} counts/rev (worst {worst:.1e})",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("episodes", nargs="*", type=Path)
    args = parser.parse_args()
    episodes = args.episodes or sorted(EPISODES_DIR.glob("episode_*"))[-1:]
    if not episodes:
        print(f"no episodes under {EPISODES_DIR}")
        return 1
    failures = [f for e in episodes for f in check_episode(e)]
    print(f"[kosha] bag check: {'FAIL' if failures else 'PASS'} ({len(failures)} failed)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

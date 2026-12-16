"""One episode = one rosbag2 MCAP with ROS 2 Jazzy types, on the topics and frames the real drivers will use
(SPEC §11.1). Written with rosbags' own typestore, so the sim needs no ROS install.

In the sim every stamp is sim time, and so is the bag's log time: there is no transport delay to record. The real
rig keeps both (§11.3). A background thread encodes the JPEGs and writes the bag, so the control loop only copies
arrays. Each episode is a folder under datasets/kosha/ (gitignored) with the bag and a calibration YAML.
"""

from __future__ import annotations

import math
import queue
import shutil
import threading
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from kosha.piper_x import REPO_ROOT

EPISODES_DIR = REPO_ROOT / "datasets" / "kosha"
JPEG_QUALITY = 90
QUEUE_LIMIT = 2000  # messages; past this the episode is marked as having dropped some
# A camera frame (x ahead, z up) -> its ROS optical frame (z ahead, x right, y down).
OPTICAL_FROM_LINK = Rotation.from_matrix([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
# livox_ros_driver2's PointCloud2 (xfer_format 0): x y z intensity float32, tag line uint8, timestamp float64 (ns).
LIVOX_POINT_STEP = 26
TYPES = {
    "/livox/lidar": "sensor_msgs/msg/PointCloud2",
    "/livox/imu": "sensor_msgs/msg/Imu",
    "/imu/base": "sensor_msgs/msg/Imu",
    "/joint_states": "sensor_msgs/msg/JointState",
    "/wheel_ticks": "std_msgs/msg/Int64MultiArray",
    "/odom": "nav_msgs/msg/Odometry",
    "/gt/odom": "nav_msgs/msg/Odometry",
    "/cmd_vel": "geometry_msgs/msg/Twist",
    "/tf": "tf2_msgs/msg/TFMessage",
    "/tf_static": "tf2_msgs/msg/TFMessage",
    "/robot_description": "std_msgs/msg/String",
}
IMU_TOPICS = {"livox": "/livox/imu", "base": "/imu/base"}


def camera_topics(name: str, depth: bool) -> dict[str, str]:
    out = {
        f"/cam/{name}/image/compressed": "sensor_msgs/msg/CompressedImage",
        f"/cam/{name}/camera_info": "sensor_msgs/msg/CameraInfo",
    }
    if depth:
        out[f"/cam/{name}/depth"] = "sensor_msgs/msg/Image"
    return out


def optical_frame(link: str) -> str:
    return link.replace("_link", "_optical_frame")


class Recorder:
    """start() / save() / discard(); in between, the sim loop calls imu(), control() and the sensor methods."""

    def __init__(self, cameras: dict, static_frames: dict, urdf_text: str, directory: Path = EPISODES_DIR) -> None:
        """``cameras``: name -> CameraSpec; ``static_frames``: child frame -> (parent, xyz, quaternion xyzw)."""
        from rosbags.typesys import Stores, get_typestore

        self.ts = get_typestore(Stores.ROS2_JAZZY)
        self.cameras, self.static_frames, self.urdf_text = cameras, static_frames, urdf_text
        self.directory = Path(directory)
        self.path: Path | None = None
        self.counts: dict[str, int] = {}
        self.dropped = 0
        self._writer = self._thread = None
        self._queue: queue.Queue = queue.Queue()

    @property
    def active(self) -> bool:
        return self._writer is not None

    # -- episode -----------------------------------------------------------------------------------------------
    def start(self, t: float, meta: dict | None = None) -> Path:
        from rosbags.rosbag2 import StoragePlugin, Writer

        if self.active:
            raise RuntimeError("an episode is already recording")
        stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        self.path = self.directory / f"episode_{stamp}"
        self.path.mkdir(parents=True, exist_ok=False)
        self._writer = Writer(self.path / "bag", version=9, storage_plugin=StoragePlugin.MCAP)
        self._writer.open()
        topics = dict(TYPES)
        for name, spec in self.cameras.items():
            topics.update(camera_topics(name, spec.depth))
        self._connections = {
            topic: self._writer.add_connection(topic, msgtype, typestore=self.ts) for topic, msgtype in topics.items()
        }
        self.counts = dict.fromkeys(topics, 0)
        self.dropped = 0
        self._meta = {"started_sim_s": t, "started_utc": stamp, **(meta or {})}
        self._thread = threading.Thread(target=self._drain, name="kosha-recorder", daemon=True)
        self._thread.start()
        self._put("/robot_description", t, lambda: self.ts.types["std_msgs/msg/String"](data=self.urdf_text))
        self._put("/tf_static", t, lambda: self._tf_static(t))
        return self.path

    def save(self, t: float) -> Path:
        path = self._close()
        meta = {
            **self._meta,
            "ended_sim_s": t,
            "duration_s": t - self._meta["started_sim_s"],
            "messages": self.counts,
            "dropped": self.dropped,
            "static_frames": {
                k: {"parent": p, "xyz": [float(v) for v in xyz], "quat_xyzw": [float(v) for v in q]}
                for k, (p, xyz, q) in self.static_frames.items()
            },
            "cameras": {
                n: dict(zip(("fx", "fy", "cx", "cy"), intrinsics(s)), width=s.resolution[0], height=s.resolution[1])
                for n, s in self.cameras.items()
            },
        }
        (path / "calibration.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
        return path

    def discard(self) -> Path:
        path = self._close()
        shutil.rmtree(path)
        return path

    def _close(self) -> Path:
        if not self.active:
            raise RuntimeError("no episode is recording")
        self._queue.put(None)
        self._thread.join()
        self._writer.close()
        self._writer = self._thread = None
        return self.path

    # -- what the sim loop records --------------------------------------------------------------------------------
    def imu(self, name: str, t: float, data: dict, frame: str) -> None:
        acc, gyro = np.array(data["linear_acceleration"]), np.array(data["angular_velocity"])
        w, x, y, z = (float(v) for v in data["orientation"])
        T = self.ts.types

        def build():
            return T["sensor_msgs/msg/Imu"](
                header=self._header(t, frame),
                orientation=T["geometry_msgs/msg/Quaternion"](x=x, y=y, z=z, w=w),
                orientation_covariance=np.zeros(9),
                angular_velocity=self._vector(gyro),
                angular_velocity_covariance=np.zeros(9),
                linear_acceleration=self._vector(acc),
                linear_acceleration_covariance=np.zeros(9),
            )

        self._put(IMU_TOPICS[name], t, build)

    def control(
        self,
        t: float,
        *,
        joint_names: list[str],
        q: np.ndarray,
        qd: np.ndarray,
        ticks: tuple[int, int],
        odom,
        cmd: tuple[float, float],
        gt: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        """Joints, wheel ticks, wheel odometry (+ its tf), the operator's command, and ground truth."""
        T = self.ts.types
        q, qd = np.asarray(q, np.float64).copy(), np.asarray(qd, np.float64).copy()
        self._put(
            "/joint_states",
            t,
            lambda: T["sensor_msgs/msg/JointState"](
                header=self._header(t, ""), name=list(joint_names), position=q, velocity=qd, effort=np.zeros(0)
            ),
        )
        layout = T["std_msgs/msg/MultiArrayLayout"](dim=[], data_offset=0)
        self._put(
            "/wheel_ticks",
            t,
            lambda: T["std_msgs/msg/Int64MultiArray"](layout=layout, data=np.array(ticks, dtype=np.int64)),
        )
        o = (odom.x, odom.y, odom.yaw, odom.v, odom.w)
        self._put("/odom", t, lambda: self._odometry(t, "odom", o))
        self._put("/tf", t, lambda: self._tf_odom(t, o))
        v, w = cmd
        self._put(
            "/cmd_vel",
            t,
            lambda: T["geometry_msgs/msg/Twist"](linear=self._vector([v, 0, 0]), angular=self._vector([0, 0, w])),
        )
        position, rotation, linear, angular = (np.array(a, dtype=np.float64) for a in gt)
        self._put("/gt/odom", t, lambda: self._ground_truth(t, position, rotation, linear, angular))

    def lidar(self, t: float, points: np.ndarray, frame: str, times: np.ndarray | None = None) -> None:
        """One frame: ``points`` in ``frame``, each return at ``times`` [s] (default: all at ``t``)."""
        points = np.asarray(points, dtype=np.float32).copy()
        stamps = np.round(np.asarray(times if times is not None else np.full(len(points), t)) * 1e9)

        def build():
            T = self.ts.types
            n = len(points)
            record = np.zeros(
                n,
                dtype=np.dtype(
                    [
                        ("x", "<f4"),
                        ("y", "<f4"),
                        ("z", "<f4"),
                        ("intensity", "<f4"),
                        ("tag", "u1"),
                        ("line", "u1"),
                        ("timestamp", "<f8"),
                    ]
                ),
            )
            record["x"], record["y"], record["z"] = points[:, 0], points[:, 1], points[:, 2]
            record["timestamp"] = stamps
            field = T["sensor_msgs/msg/PointField"]
            fields = [
                field(name="x", offset=0, datatype=7, count=1),
                field(name="y", offset=4, datatype=7, count=1),
                field(name="z", offset=8, datatype=7, count=1),
                field(name="intensity", offset=12, datatype=7, count=1),
                field(name="tag", offset=16, datatype=2, count=1),
                field(name="line", offset=17, datatype=2, count=1),
                field(name="timestamp", offset=18, datatype=8, count=1),
            ]
            return T["sensor_msgs/msg/PointCloud2"](
                header=self._header(t, frame),
                height=1,
                width=n,
                fields=fields,
                is_bigendian=False,
                point_step=LIVOX_POINT_STEP,
                row_step=LIVOX_POINT_STEP * n,
                data=np.frombuffer(record.tobytes(), dtype=np.uint8),
                is_dense=True,
            )

        self._put("/livox/lidar", t, build)

    def camera(self, name: str, t: float, rgb: np.ndarray, depth_m: np.ndarray | None = None) -> None:
        spec = self.cameras[name]
        frame = optical_frame(spec.frame)
        rgb = np.ascontiguousarray(rgb[..., :3], dtype=np.uint8).copy()
        T = self.ts.types

        def image():
            from PIL import Image

            buffer = BytesIO()
            Image.fromarray(rgb).save(buffer, format="JPEG", quality=JPEG_QUALITY)
            return T["sensor_msgs/msg/CompressedImage"](
                header=self._header(t, frame), format="jpeg", data=np.frombuffer(buffer.getvalue(), dtype=np.uint8)
            )

        self._put(f"/cam/{name}/image/compressed", t, image)
        self._put(f"/cam/{name}/camera_info", t, lambda: self._camera_info(t, spec, frame))
        if depth_m is not None and spec.depth:
            mm = np.nan_to_num(np.asarray(depth_m, np.float32) * 1000.0, nan=0.0, posinf=0.0, neginf=0.0)
            mm = np.clip(mm, 0, 65535).astype("<u2")
            height, width = mm.shape[:2]
            self._put(
                f"/cam/{name}/depth",
                t,
                lambda: T["sensor_msgs/msg/Image"](
                    header=self._header(t, frame),
                    height=height,
                    width=width,
                    encoding="16UC1",
                    is_bigendian=0,
                    step=2 * width,
                    data=np.frombuffer(mm.tobytes(), dtype=np.uint8),
                ),
            )

    # -- the writer thread ----------------------------------------------------------------------------------------
    def _put(self, topic: str, t: float, build) -> None:
        if self._queue.qsize() > QUEUE_LIMIT:
            self.dropped += 1
            return
        self._queue.put((topic, int(round(t * 1e9)), build))

    def _drain(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            topic, stamp, build = item
            message = build()
            self._writer.write(self._connections[topic], stamp, self.ts.serialize_cdr(message, message.__msgtype__))
            self.counts[topic] += 1

    # -- message parts ---------------------------------------------------------------------------------------------
    def _header(self, t: float, frame: str):
        T = self.ts.types
        ns = int(round(t * 1e9))
        stamp = T["builtin_interfaces/msg/Time"](sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)
        return T["std_msgs/msg/Header"](stamp=stamp, frame_id=frame)

    def _vector(self, v):
        return self.ts.types["geometry_msgs/msg/Vector3"](x=float(v[0]), y=float(v[1]), z=float(v[2]))

    def _quaternion(self, xyzw):
        return self.ts.types["geometry_msgs/msg/Quaternion"](
            x=float(xyzw[0]), y=float(xyzw[1]), z=float(xyzw[2]), w=float(xyzw[3])
        )

    def _transform(self, t: float, parent: str, child: str, xyz, xyzw):
        T = self.ts.types
        return T["geometry_msgs/msg/TransformStamped"](
            header=self._header(t, parent),
            child_frame_id=child,
            transform=T["geometry_msgs/msg/Transform"](translation=self._vector(xyz), rotation=self._quaternion(xyzw)),
        )

    def _tf_static(self, t: float):
        transforms = [self._transform(t, p, c, xyz, q) for c, (p, xyz, q) in self.static_frames.items()]
        for spec in self.cameras.values():
            transforms.append(
                self._transform(t, spec.frame, optical_frame(spec.frame), (0, 0, 0), OPTICAL_FROM_LINK.as_quat())
            )
        return self.ts.types["tf2_msgs/msg/TFMessage"](transforms=transforms)

    def _tf_odom(self, t: float, o):
        x, y, yaw = o[:3]
        q = (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))
        return self.ts.types["tf2_msgs/msg/TFMessage"](
            transforms=[self._transform(t, "odom", "base_link", (x, y, 0.0), q)]
        )

    def _odometry(self, t: float, parent: str, o):
        T = self.ts.types
        x, y, yaw, v, w = o
        pose = T["geometry_msgs/msg/Pose"](
            position=T["geometry_msgs/msg/Point"](x=x, y=y, z=0.0),
            orientation=self._quaternion((0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))),
        )
        twist = T["geometry_msgs/msg/Twist"](linear=self._vector([v, 0, 0]), angular=self._vector([0, 0, w]))
        return T["nav_msgs/msg/Odometry"](
            header=self._header(t, parent),
            child_frame_id="base_link",
            pose=T["geometry_msgs/msg/PoseWithCovariance"](pose=pose, covariance=np.zeros(36)),
            twist=T["geometry_msgs/msg/TwistWithCovariance"](twist=twist, covariance=np.zeros(36)),
        )

    def _ground_truth(self, t: float, position, rotation, linear, angular):
        """base_link in the world, twist in base_link (as nav_msgs/Odometry wants)."""
        T = self.ts.types
        pose = T["geometry_msgs/msg/Pose"](
            position=T["geometry_msgs/msg/Point"](x=position[0], y=position[1], z=position[2]),
            orientation=self._quaternion(Rotation.from_matrix(rotation).as_quat()),
        )
        twist = T["geometry_msgs/msg/Twist"](
            linear=self._vector(rotation.T @ linear), angular=self._vector(rotation.T @ angular)
        )
        return T["nav_msgs/msg/Odometry"](
            header=self._header(t, "world"),
            child_frame_id="base_link",
            pose=T["geometry_msgs/msg/PoseWithCovariance"](pose=pose, covariance=np.zeros(36)),
            twist=T["geometry_msgs/msg/TwistWithCovariance"](twist=twist, covariance=np.zeros(36)),
        )

    def _camera_info(self, t: float, spec, frame: str):
        T = self.ts.types
        fx, fy, cx, cy = intrinsics(spec)
        width, height = spec.resolution
        return T["sensor_msgs/msg/CameraInfo"](
            header=self._header(t, frame),
            height=height,
            width=width,
            distortion_model="plumb_bob",
            d=np.zeros(5),
            k=np.array([fx, 0, cx, 0, fy, cy, 0, 0, 1], dtype=np.float64),
            r=np.eye(3).reshape(9),
            p=np.array([fx, 0, cx, 0, 0, fy, cy, 0, 0, 0, 1, 0], dtype=np.float64),
            binning_x=0,
            binning_y=0,
            roi=T["sensor_msgs/msg/RegionOfInterest"](x_offset=0, y_offset=0, height=0, width=0, do_rectify=False),
        )


def intrinsics(spec) -> tuple[float, float, float, float]:
    """fx, fy, cx, cy of the sim's pinhole camera (square pixels)."""
    width, height = spec.resolution
    f = width / 2.0 / math.tan(math.radians(spec.hfov_deg) / 2.0)
    return f, f, width / 2.0, height / 2.0

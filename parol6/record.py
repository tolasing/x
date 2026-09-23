"""Demonstration recording for the PAROL6 cleaning task, in robomimic's HDF5 layout.
Records the articulation's own 9-DOF joint targets by name; observations split into ``obs/`` vs ``privileged/``."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Matches robomimic's `data/demo_N/{obs,next_obs,actions,rewards,dones}` layout so
# `robomimic.scripts.train` needs no conversion step.
ROBOMIMIC_VERSION = "0.4.0"


@dataclass
class EpisodeBuffer:
    """One demonstration, accumulated in memory until it is known to be worth keeping."""

    obs: dict[str, list] = field(default_factory=dict)
    privileged: dict[str, list] = field(default_factory=dict)
    actions: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    dones: list = field(default_factory=list)
    started: float = field(default_factory=time.monotonic)

    def __len__(self) -> int:
        return len(self.actions)

    def append(self, obs, privileged, action, reward, done) -> None:
        for store, incoming in ((self.obs, obs), (self.privileged, privileged)):
            for key, value in incoming.items():
                store.setdefault(key, []).append(np.asarray(value, dtype=np.float32).ravel())
        self.actions.append(np.asarray(action, dtype=np.float32).ravel())
        self.rewards.append(float(reward))
        self.dones.append(bool(done))


class DemoRecorder:
    """Accumulates episodes and writes them out as one robomimic HDF5 file.
    Episodes are written only when ended explicitly, so a fumbled demo can be dropped instead of poisoning it."""

    def __init__(self, path: "str | Path", env_meta: dict | None = None, *, min_steps: int = 20):
        self.path = Path(path)
        self.env_meta = dict(env_meta or {})
        self.min_steps = int(min_steps)
        self.episode: EpisodeBuffer | None = None
        self.written = 0
        self.dropped = 0
        self._file = None

    # episode control

    def start(self) -> None:
        if self.episode is not None and len(self.episode):
            self.end(success=False, reason="superseded by a new episode")
        self.episode = EpisodeBuffer()

    def record(self, obs: dict, privileged: dict, action, reward: float = 0.0, done: bool = False) -> None:
        if self.episode is None:
            return
        self.episode.append(obs, privileged, action, reward, done)

    def end(self, *, success: bool, reason: str = "") -> bool:
        """Close the current episode. Returns True if it was kept."""
        episode = self.episode
        self.episode = None
        if episode is None:
            return False
        if len(episode) < self.min_steps:
            self.dropped += 1
            print(
                f"[parol6_record] dropped a {len(episode)}-step episode (under the "
                f"{self.min_steps}-step floor){f': {reason}' if reason else ''}",
                flush=True,
            )
            return False
        self._write(episode, success=success)
        self.written += 1
        print(
            f"[parol6_record] wrote demo_{self.written - 1}: {len(episode)} steps, "
            f"success={success}{f' ({reason})' if reason else ''}",
            flush=True,
        )
        return True

    # the file

    def _ensure_file(self):
        import h5py

        if self._file is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = h5py.File(self.path, "w")
            self._file.create_group("data")
        return self._file

    def _write(self, episode: EpisodeBuffer, *, success: bool) -> None:
        handle = self._ensure_file()
        group = handle["data"].create_group(f"demo_{self.written}")
        actions = np.stack(episode.actions)
        group.create_dataset("actions", data=actions)
        group.create_dataset("rewards", data=np.asarray(episode.rewards, dtype=np.float32))
        dones = np.asarray(episode.dones, dtype=np.int64)
        # robomimic wants the terminal step flagged; an operator ending a demo IS the
        # terminal step even when nothing in the sim said so.
        dones[-1] = 1
        group.create_dataset("dones", data=dones)

        obs_group = group.create_group("obs")
        next_group = group.create_group("next_obs")
        for key, values in episode.obs.items():
            stacked = np.stack(values)
            obs_group.create_dataset(key, data=stacked)
            # next_obs is obs shifted by one with the last row repeated; robomimic
            # expects it present though BC itself doesn't use it.
            next_group.create_dataset(key, data=np.vstack([stacked[1:], stacked[-1:]]))
        privileged_group = group.create_group("privileged")
        for key, values in episode.privileged.items():
            privileged_group.create_dataset(key, data=np.stack(values))

        group.attrs["num_samples"] = int(actions.shape[0])
        group.attrs["success"] = bool(success)

    def close(self) -> None:
        if self.episode is not None and len(self.episode):
            self.end(success=False, reason="session ended with an episode open")
        if self._file is None:
            print("[parol6_record] no episodes were long enough to write", flush=True)
            return
        total = int(sum(self._file["data"][k].attrs["num_samples"] for k in self._file["data"]))
        self._file["data"].attrs["total"] = total
        self._file["data"].attrs["env_args"] = json.dumps(self.env_meta)
        self._file.attrs["robomimic_version"] = ROBOMIMIC_VERSION
        self._file.close()
        self._file = None
        print(
            f"[parol6_record] {self.path}: {self.written} demo(s), {total} steps, "
            f"{self.dropped} dropped",
            flush=True,
        )


def observation(dof_names, joint_positions, joint_velocities, tool_position, tool_quat_wxyz, rail) -> dict:
    """What a policy is allowed to see. Proprioception plus the tool pose.
    Deliberately not the spill state -- nothing here is something a real PAROL6 couldn't read off its own encoders."""
    return {
        "joint_pos": np.asarray(joint_positions, dtype=np.float32),
        "joint_vel": np.asarray(joint_velocities, dtype=np.float32),
        "tool_pos": np.asarray(tool_position, dtype=np.float32),
        "tool_quat": np.asarray(tool_quat_wxyz, dtype=np.float32),
        "rail_pos": np.asarray([rail], dtype=np.float32),
    }


def action_vector(dof_names: list[str], targets: dict[str, float]) -> np.ndarray:
    """The articulation's own DOF vector, filled by name.
    Never by index: the rail lands at DOF 0 ahead of every arm joint, so any hardcoded index already moved once."""
    return np.asarray([float(targets.get(name, 0.0)) for name in dof_names], dtype=np.float32)


__all__ = [
    "DemoRecorder",
    "EpisodeBuffer",
    "action_vector",
    "observation",
]

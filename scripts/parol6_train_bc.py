"""Behaviour cloning on recorded PAROL6 cleaning demonstrations, via robomimic.
Ships first: the 8 GB dev GPU rules out a VLA, and RL needs parallel envs the GPU-only PBD fluid can't give."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# What a policy may condition on; deliberately excludes `privileged/` scores, which
# exist only because this is a simulator.
OBS_KEYS = ("joint_pos", "joint_vel", "tool_pos", "tool_quat", "rail_pos")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="recorded HDF5")
    parser.add_argument("--output", type=Path, default=Path("runs/bc"), help="output directory")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=[512, 512],
        help="MLP hidden sizes for the policy",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="inspect the dataset and build the model, but do not train. The cheap "
        "check that the whole pipeline lines up before spending epochs on it",
    )
    return parser.parse_args()


def describe(path: Path) -> dict:
    """Report what is actually in the file, before anything trains on it."""
    import h5py

    with h5py.File(path, "r") as handle:
        demos = list(handle["data"].keys())
        meta = json.loads(handle["data"].attrs.get("env_args", "{}"))
        first = handle[f"data/{demos[0]}"]
        info = {
            "demos": len(demos),
            "total_steps": int(handle["data"].attrs.get("total", 0)),
            "action_dim": int(first["actions"].shape[1]),
            "obs": {k: int(first["obs"][k].shape[1]) for k in first["obs"]},
            "successes": sum(
                int(handle[f"data/{d}"].attrs.get("success", False)) for d in demos
            ),
            "synthetic": bool(meta.get("synthetic", False)),
            "input": meta.get("input", "?"),
            "dof_names": meta.get("dof_names", []),
        }
    return info


def main() -> int:
    args = _parse_args()
    if not args.dataset.is_file():
        raise SystemExit(f"no dataset at {args.dataset}")

    info = describe(args.dataset)
    print(f"[parol6_bc] {args.dataset}", flush=True)
    print(
        f"[parol6_bc]   {info['demos']} demo(s), {info['total_steps']} steps, "
        f"{info['successes']} marked successful, source={info['input']}",
        flush=True,
    )
    print(
        f"[parol6_bc]   action dim {info['action_dim']} "
        f"({', '.join(info['dof_names'])})",
        flush=True,
    )
    print(f"[parol6_bc]   obs {info['obs']}", flush=True)
    if info["synthetic"]:
        print(
            "[parol6_bc] NOTE: this dataset is SYNTHETIC -- it was produced by "
            "--demo-replay from a fixed stick schedule, not by an operator. It is "
            "fine for checking that the pipeline trains, and a policy cloned from it "
            "learns the schedule rather than the task. Record real demonstrations "
            "with --vr or a gamepad before reading anything into a result.",
            flush=True,
        )
    if info["successes"] == 0:
        print(
            "[parol6_bc] NOTE: no demonstration in this file is marked successful. "
            "Behaviour cloning has no mechanism for ignoring a bad demonstration -- "
            "it will reproduce whatever it is shown, failures included.",
            flush=True,
        )

    import robomimic.utils.obs_utils as ObsUtils
    import robomimic.utils.tensor_utils as TensorUtils
    import robomimic.utils.torch_utils as TorchUtils
    from robomimic.config import config_factory
    from robomimic.algo import algo_factory
    from robomimic.utils.dataset import SequenceDataset

    config = config_factory(algo_name="bc")
    with config.values_unlocked():
        config.train.data = str(args.dataset)
        config.train.output_dir = str(args.output)
        config.train.num_epochs = int(args.epochs)
        config.train.batch_size = int(args.batch_size)
        config.train.hdf5_cache_mode = "all"
        config.train.num_data_workers = 0
        config.observation.modalities.obs.low_dim = list(OBS_KEYS)
        config.observation.modalities.obs.rgb = []
        config.algo.optim_params.policy.learning_rate.initial = float(args.lr)
        config.algo.actor_layer_dims = list(args.layers)
    ObsUtils.initialize_obs_utils_with_config(config)

    dataset = SequenceDataset(
        hdf5_path=str(args.dataset),
        obs_keys=OBS_KEYS,
        dataset_keys=("actions", "rewards", "dones"),
        frame_stack=1,
        seq_length=1,
        hdf5_cache_mode="all",
        load_next_obs=False,
    )
    shapes = {k: (v,) for k, v in info["obs"].items()}
    device = TorchUtils.get_torch_device(try_to_use_cuda=True)
    model = algo_factory(
        algo_name="bc",
        config=config,
        obs_key_shapes=shapes,
        ac_dim=info["action_dim"],
        device=device,
    )
    print(f"[parol6_bc] device={device}, {len(dataset)} training samples", flush=True)
    if args.validate:
        print(
            "PASS: parol6 bc -- dataset loads, obs shapes match the model, and the "
            "policy builds. --validate stops here without training",
            flush=True,
        )
        return 0

    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    model.set_train()
    for epoch in range(1, int(args.epochs) + 1):
        losses = []
        for batch in loader:
            # robomimic's own order: move to device first, then let the algo filter and
            # normalise the batch.
            batch = TensorUtils.to_float(TensorUtils.to_device(batch, device))
            processed = model.process_batch_for_training(batch)
            processed = model.postprocess_batch_for_training(processed, obs_normalization_stats=None)
            info_step = model.train_on_batch(processed, epoch, validate=False)
            losses.append(float(info_step["losses"]["action_loss"]))
        model.on_epoch_end(epoch)
        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
            print(
                f"[parol6_bc] epoch {epoch:3d}/{args.epochs}  "
                f"action_loss {sum(losses) / max(1, len(losses)):.6f}",
                flush=True,
            )
    checkpoint = args.output / "model.pth"
    torch.save({"model": model.serialize(), "config": config.dump()}, checkpoint)
    print(f"PASS: parol6 bc -- trained {args.epochs} epochs, saved {checkpoint}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

import os
from collections import OrderedDict
from pathlib import Path

import torch

from shared import device as dev
from shared.atomic_io import atomic_torch_save

LATEST = "latest.pt"
PREVIOUS = "latest_prev.pt"
PENDING = "latest_new.pt"
POOLS = ("fake_B_pool", "fake_gc_B_pool")
NETS = ("netG_AB", "netD_B", "netD_gc_B")
OPTS = ("opt_G", "opt_D")


def to_cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, OrderedDict):
        return OrderedDict((k, to_cpu(v)) for k, v in value.items())
    if isinstance(value, dict):
        return {k: to_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(to_cpu(v) for v in value)
    return value


def cpu_state(state_dict):
    return OrderedDict((k, to_cpu(v)) for k, v in state_dict.items())


def bad_tensors(value, path=""):
    if torch.is_tensor(value):
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            return [path]
        return []
    if isinstance(value, dict):
        return [b for k, v in value.items() for b in bad_tensors(v, f"{path}/{k}")]
    if isinstance(value, (list, tuple)):
        return [b for i, v in enumerate(value) for b in bad_tensors(v, f"{path}/{i}")]
    return []


def require_finite(value, step):
    bad = bad_tensors(value)
    if bad:
        raise FloatingPointError(
            f"STOP: non-finite values (NaN/Inf) in model state at step {step}: {bad[:3]}. "
            "Checkpoint not overwritten; last valid checkpoint preserved in latest.pt. "
            "Do not change settings; keep log.jsonl for review."
        )


def pack(trainer, ema, step, run_config):
    return {
        "step": int(step),
        "run_config": run_config,
        "nets": {name: cpu_state(getattr(trainer, name).state_dict()) for name in NETS},
        "ema": cpu_state(ema),
        "opts": {name: to_cpu(getattr(trainer, name).state_dict()) for name in OPTS},
        "pools": {
            name: {
                "num_imgs": int(getattr(trainer, name).num_imgs),
                "images": [to_cpu(i) for i in getattr(trainer, name).images],
            }
            for name in POOLS
        },
        "rng": dev.rng_state(trainer.device),
    }


def save(run_dir, state):
    require_finite({k: state[k] for k in ("nets", "ema", "opts", "pools")}, state["step"])
    root = Path(run_dir)
    atomic_torch_save(root / PENDING, state)
    if (root / LATEST).is_file():
        os.replace(root / LATEST, root / PREVIOUS)
    os.replace(root / PENDING, root / LATEST)


def load(run_dir):
    root = Path(run_dir)
    present = [root / name for name in (LATEST, PENDING, PREVIOUS) if (root / name).is_file()]
    failures = []
    for path in present:
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
            if not isinstance(state, dict) or "step" not in state or "rng" not in state:
                raise ValueError("missing required fields")
        except Exception as exc:
            failures.append(f"{path.name}: {type(exc).__name__}")
            print(f"WARNING: failed to read {path.name}, trying another checkpoint.", flush=True)
            continue
        return state
    if failures:
        raise RuntimeError(
            "Failed to read any checkpoint (" + ", ".join(failures) + "). "
            "Stopping to avoid restarting from scratch."
        )
    return None


def restore(trainer, ema, state, run_config):
    old = state["run_config"]
    if old != run_config:
        changed = sorted(k for k in set(old) | set(run_config) if old.get(k) != run_config.get(k))
        raise ValueError(f"Resume refused: checkpoint settings differ at {changed}.")
    for name in NETS:
        getattr(trainer, name).load_state_dict(state["nets"][name])
    ema.clear()
    for k, v in state["ema"].items():
        ema[k] = v.detach().to(device=trainer.device).clone()
    for name in OPTS:
        getattr(trainer, name).load_state_dict(state["opts"][name])
    for name in POOLS:
        pool = getattr(trainer, name)
        pool.num_imgs = int(state["pools"][name]["num_imgs"])
        pool.images = [i.to(trainer.device) for i in state["pools"][name]["images"]]
    dev.set_rng_state(state["rng"], trainer.device)
    return int(state["step"])

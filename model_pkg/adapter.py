from pathlib import Path

import torch

from model_pkg import settings, training
from model_pkg.device_probe import parity_tensors as device_parity
from model_pkg.device_probe import probe
from shared import device as dev


def get_model_spec():
    return {
        "package_name": settings.PACKAGE_NAME,
        "model_family": settings.MODEL_FAMILY,
        "measured_vram_gb_default": 23.4,
        "min_vram_gb_default": 28.0,
        "min_ram_gb": 16.0,
        "min_disk_gb": 10.0,
        "expected_hours_per_fold_a100": 5.6,
        "precision": "float32",
        "total_steps": settings.TOTAL_STEPS,
        "checkpoint_milestones": settings.milestone_names(),
    }


def get_protocol_config(fold):
    return settings.protocol(fold)


def preflight_check(repo_root, weights_dir, device, allow_cpu_test=False, skip_kaiko_download=False):
    if device == "cpu" and not allow_cpu_test:
        return {"ok": False, "messages": ["LỖI: không train thật trên CPU."], "details": {}}
    try:
        chosen = training.choose_device(device)
    except RuntimeError as exc:
        return {"ok": False, "messages": [f"LỖI: {exc}"], "details": {}}
    messages = [f"Thiết bị: {chosen.type}; PyTorch {torch.__version__}; độ chính xác float32."]
    if chosen.type == "mps" and dev.mps_fallback_enabled():
        messages.append(
            "CẢNH BÁO: PYTORCH_ENABLE_MPS_FALLBACK đang bật, một số phép tính có thể chạy trên CPU và rất chậm."
        )
    ok, probe_messages, details = probe(chosen)
    dev.empty_cache(chosen)
    return {
        "ok": ok,
        "messages": messages + probe_messages,
        "details": {"device": chosen.type, "relative_difference": details},
    }


def parity_tensors(device, weights_dir=None):
    return device_parity(device)


def run_training(
    fold,
    data_dir,
    run_dir,
    weights_dir=None,
    device_str="auto",
    stop_after_steps=0,
    test_overrides=None,
):
    return training.train(
        fold=fold,
        data_dir=data_dir,
        run_dir=run_dir,
        device_str=device_str,
        stop_after_steps=stop_after_steps,
        test_overrides=test_overrides,
    )


def list_return_artifacts(run_dir, include_latest=False):
    root = Path(run_dir)
    names = settings.milestone_names() + ["log.jsonl", "loi_loss.json", "run_manifest.json", "TRAIN_DONE.json"]
    if include_latest:
        names.append("latest.pt")
    return [root / name for name in names if (root / name).is_file()]

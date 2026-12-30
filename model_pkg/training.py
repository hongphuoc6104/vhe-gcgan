import copy
import json
import math
import resource
import signal
import sys
import threading
import time
from pathlib import Path

import torch

from model_pkg import checkpoint, settings
from model_pkg.data import BankSteps, make_loader
from model_pkg.gcgan import GcGANTrainer, init_ema, lr_at, update_ema
from shared import device as dev
from shared.atomic_io import atomic_torch_save, atomic_write_json, atomic_write_text
from shared.manifest import SettingsChangedError, validate_protocol_lock

WARMUP_STEPS = 2
TEST_KEYS = {
    "total_steps",
    "milestones",
    "batch_size",
    "crop",
    "pool_size",
    "save_every",
    "checkpoint_seconds",
    "log_every",
}


class StepClock:
    def __init__(self, device):
        self.device = device
        self.started = time.monotonic()
        self.steps = 0
        self.warm = False

    def tick(self):
        self.steps += 1
        if self.steps == WARMUP_STEPS and not self.warm:
            dev.synchronize(self.device)
            self.started, self.steps, self.warm = time.monotonic(), 0, True

    def seconds_per_step(self):
        dev.synchronize(self.device)
        return (time.monotonic() - self.started) / self.steps if self.steps else 0.0


class StopFlag:
    def __init__(self):
        self.requested = False
        self.previous = {}

    def _handle(self, signum, frame):
        if self.requested:
            raise KeyboardInterrupt
        self.requested = True
        print("Đã nhận lệnh dừng: chờ xong bước hiện tại rồi lưu checkpoint.", flush=True)

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                self.previous[sig] = signal.signal(sig, self._handle)
        return self

    def __exit__(self, *exc):
        for sig, handler in self.previous.items():
            signal.signal(sig, handler)
        return False


def ram_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1024 ** 2 if sys.platform == "darwin" else rss / 1024


def choose_device(device_str):
    if device_str == "cpu":
        return torch.device("cpu")
    return dev.pick_device(allow_cpu=False)


def verify_config(cfg, fold):
    problems = validate_protocol_lock(settings.protocol(fold), cfg)
    if problems:
        raise SettingsChangedError("Từ chối chạy, thiết lập đã bị đổi: " + " ".join(problems))


def run_options(fold, device, test_overrides):
    cfg = settings.protocol(fold)
    verify_config(cfg, fold)
    run = {
        "save_every": settings.SAVE_EVERY,
        "checkpoint_seconds": settings.CHECKPOINT_SECONDS,
        "log_every": settings.LOG_EVERY,
    }
    if test_overrides:
        if device.type != "cpu":
            raise SettingsChangedError("Từ chối chạy: test_overrides chỉ dùng cho kiểm thử trên CPU.")
        unknown = sorted(set(test_overrides) - TEST_KEYS)
        if unknown:
            raise SettingsChangedError(f"Từ chối chạy: không được đổi {unknown}.")
        for key, value in test_overrides.items():
            (run if key in run else cfg)[key] = copy.deepcopy(value)
        cfg["test_overrides"] = True
    return cfg, run


def trim_log(path, step):
    if not path.is_file():
        return
    kept = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if int(row["step"]) <= step:
            kept.append(line)
    atomic_write_text(path, "".join(line + "\n" for line in kept))


def require_milestones(run_dir, milestones, step):
    due = [n for n in milestones if n <= step]
    missing = [name for name in settings.milestone_names(due) if not (run_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"Thiếu bộ sinh đã xuất trước đó: {missing}. Hãy khôi phục các tệp này.")
    return settings.milestone_names(due)


def check_losses(losses, step):
    bad = {k: v for k, v in losses.items() if not math.isfinite(v)}
    if bad:
        raise FloatingPointError(
            f"DỪNG: loss không hữu hạn (NaN/Inf) ở bước {step}: {bad}. "
            "Checkpoint tốt gần nhất vẫn còn trong latest.pt. "
            "Không sửa thiết lập, hãy gửi log.jsonl và loi_loss.json cho nhóm tác giả."
        )


def train(fold, data_dir, run_dir, device_str="auto", stop_after_steps=0, test_overrides=None):
    device = choose_device(device_str)
    cfg, run = run_options(fold, device, test_overrides)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    total = int(cfg["total_steps"])
    milestones = tuple(cfg["milestones"])
    dataset = BankSteps(Path(data_dir) / "10X_full", total, cfg["batch_size"], cfg["crop"], cfg["seed"])
    dataset.check()

    dev.seed_all(cfg["seed"], device)
    dev.reset_peak_memory(device)
    trainer = GcGANTrainer(cfg, device)
    ema = init_ema(trainer.netG_AB, device)
    start = 0
    state = checkpoint.load(run_dir)
    if state is not None:
        start = checkpoint.restore(trainer, ema, state, cfg)
        del state
        print(f"Chạy tiếp từ bước {start}/{total}.", flush=True)
    require_milestones(run_dir, milestones, start)
    log_path = run_dir / "log.jsonl"
    trim_log(log_path, start)

    end = min(total, int(stop_after_steps)) if stop_after_steps else total
    losses, speed = {}, 0.0
    step_done = start
    clock, saved_at = StepClock(device), time.monotonic()
    if start < end:
        loader = make_loader(dataset, start, end, device)
        with StopFlag() as stop, open(log_path, "a", encoding="utf-8", buffering=1) as log:
            for step, batch in zip(range(start, end), loader):
                lr = lr_at(step, total, cfg["lr"])
                trainer.set_lr(lr)
                losses = trainer.step(batch)
                n = step + 1
                try:
                    check_losses(losses, n)
                except FloatingPointError:
                    atomic_write_json(
                        run_dir / "loi_loss.json", {"step": n, "losses": {k: repr(v) for k, v in losses.items()}}
                    )
                    raise
                update_ema(ema, trainer.netG_AB, cfg["ema_decay"])
                step_done = n
                clock.tick()
                memory = dev.peak_memory_gb(device)
                if n % run["log_every"] == 0 or n == end:
                    speed = clock.seconds_per_step()
                    row = {"step": n, "lr": lr, "sec_per_step": speed, "peak_memory_gb": memory, **losses}
                    log.write(json.dumps(row) + "\n")
                    if n % (10 * run["log_every"]) == 0 or n == end:
                        left = (total - n) * speed / 3600.0
                        print(
                            f"bước {n}/{total} | {speed:.2f} giây/bước | còn khoảng {left:.1f} giờ | "
                            f"bộ nhớ {memory:.1f} GB | G {losses['G']:.4f} | D {losses['D']:.4f}",
                            flush=True,
                        )
                if n in milestones:
                    outputs = {
                        "ema": checkpoint.cpu_state(ema),
                        "raw": checkpoint.cpu_state(trainer.netG_AB.state_dict()),
                    }
                    checkpoint.require_finite(outputs, n)
                    for kind, weights in outputs.items():
                        atomic_torch_save(run_dir / f"gen_{n:06d}_{kind}.pt", weights)
                late = time.monotonic() - saved_at >= run["checkpoint_seconds"]
                if n % run["save_every"] == 0 or n == end or n in milestones or late or stop.requested:
                    checkpoint.save(run_dir, checkpoint.pack(trainer, ema, n, cfg))
                    saved_at = time.monotonic()
                if stop.requested and n < end:
                    print(f"Đã lưu ở bước {n}. Chạy lại đúng lệnh cũ để tiếp tục.", flush=True)
                    raise KeyboardInterrupt
    files = require_milestones(run_dir, milestones, step_done)
    dev.synchronize(device)
    result = {
        "final_step": step_done,
        "total_steps": total,
        "sec_per_step": speed,
        "peak_vram_gb": dev.peak_memory_gb(device),
        "peak_ram_mb": ram_mb(),
        "milestone_files": files,
        "last_losses": losses,
        "completed": step_done >= total,
    }
    del trainer, ema
    dev.empty_cache(device)
    return result

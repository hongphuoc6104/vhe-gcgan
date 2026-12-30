import copy
import importlib.util
import json
import os
import random
import signal
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_pkg import adapter, checkpoint, device_probe, settings, training
from model_pkg.data import make_loader
from model_pkg.device_probe import probe
from model_pkg.gcgan import GcGANTrainer, lr_at, rot90_ccw, rot90_cw
from model_pkg.third_party.cut import networks
from shared.manifest import SettingsChangedError

STEPS = 8
OVERRIDES = {
    "total_steps": STEPS,
    "milestones": [2, 4, 6, 8],
    "batch_size": 2,
    "crop": 32,
    "pool_size": 3,
    "save_every": 100,
    "log_every": 1,
}
EXPORTS = settings.milestone_names(OVERRIDES["milestones"])
ORIGINAL = os.environ.get("GCGAN_ORIGINAL_TRAINER")
ORIGINAL_CUT = os.environ.get("GCGAN_ORIGINAL_CUT")
OPENED = []
RECORD = {"on": False}


def _audit(event, args):
    if RECORD["on"] and event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        OPENED.append(os.fsdecode(args[0]))


def make_bank(root):
    bank = Path(root) / "10X_full"
    bank.mkdir(parents=True)
    rng = np.random.default_rng(7)
    for name in ("train_tho", "train_he", "val_tho", "val_he", "test_tho", "test_he"):
        np.save(bank / f"{name}.npy", rng.integers(0, 256, (6, 40, 40, 3), dtype=np.uint8))
    return Path(root)


def run(data, out, stop=0, **extra):
    return adapter.run_training(
        fold=0,
        data_dir=data,
        run_dir=out,
        device_str="cpu",
        stop_after_steps=stop,
        test_overrides={**copy.deepcopy(OVERRIDES), **extra},
    )


def read(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def rows(out):
    return [json.loads(line) for line in (Path(out) / "log.jsonl").read_text().splitlines()]


def largest(a, b):
    if torch.is_tensor(a):
        assert a.shape == b.shape and a.dtype == b.dtype
        return float((a.double() - b.double()).abs().max()) if a.numel() else 0.0
    if isinstance(a, np.ndarray):
        return float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())
    if isinstance(a, dict):
        assert set(a) == set(b), set(a) ^ set(b)
        return max([largest(a[k], b[k]) for k in a], default=0.0)
    if isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        return max([largest(x, y) for x, y in zip(a, b)], default=0.0)
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b))
    assert a == b, (a, b)
    return 0.0


def patched_step(action):
    original = GcGANTrainer.step
    calls = []

    def step(trainer, batch):
        calls.append(1)
        action(len(calls))
        return original(trainer, batch)

    return mock.patch.object(GcGANTrainer, "step", step)


class TestGcGAN(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.data = make_bank(cls.root / "data")
        cls.full = cls.root / "full"
        sys.addaudithook(_audit)
        RECORD["on"] = True
        try:
            cls.result = run(cls.data, cls.full)
        finally:
            RECORD["on"] = False

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def assert_same_run(self, other, label):
        a, b = read(self.full / "latest.pt"), read(other / "latest.pt")
        gaps = {k: largest(a[k], b[k]) for k in ("nets", "ema", "opts", "pools", "rng", "step")}
        keys = ("step", "lr", *self.result["last_losses"])
        mine, theirs = rows(self.full), rows(other)
        gaps["losses"] = largest([[r[k] for k in keys] for r in mine], [[r[k] for k in keys] for r in theirs])
        gaps["exports"] = max(largest(read(self.full / n), read(other / n)) for n in EXPORTS)
        print(f"\n[{label}] largest differences: {gaps}")
        self.assertEqual(max(gaps.values()), 0.0)

    def test_protocol_values(self):
        cfg = adapter.get_protocol_config(3)
        expected = {
            "seed": 2029, "total_steps": 41000, "batch_size": 4, "crop": 384, "precision": "float32",
            "geometry": "rot90_cw", "lambda_G": 1.0, "lambda_AB": 10.0, "lambda_gc": 2.0, "identity": 0.5,
            "pool_size": 50, "lr": 2e-4, "beta1": 0.5, "beta2": 0.999, "ema_decay": 0.999,
            "init_type": "xavier", "norm": "instance", "gan_mode": "lsgan",
        }
        self.assertEqual({k: cfg[k] for k in expected}, expected)
        self.assertEqual(
            settings.milestone_names(),
            [f"gen_{n}_{k}.pt" for n in ("010250", "020500", "030750", "041000") for k in ("ema", "raw")],
        )
        self.assertEqual(lr_at(20499, 41000, 2e-4), 2e-4)
        self.assertAlmostEqual(lr_at(30750, 41000, 2e-4), 1e-4)
        self.assertLessEqual(settings.CHECKPOINT_SECONDS, 1800)

    def test_rotation_is_clockwise_and_inverts(self):
        x = torch.arange(4.0).reshape(1, 1, 2, 2)
        self.assertEqual(rot90_cw(x).flatten().tolist(), [2.0, 0.0, 3.0, 1.0])
        self.assertTrue(torch.equal(rot90_ccw(rot90_cw(x)), x))

    def test_full_run_exports_eight_generators(self):
        self.assertTrue(self.result["completed"])
        self.assertEqual(self.result["milestone_files"], EXPORTS)
        for name in EXPORTS:
            self.assertTrue(all(torch.isfinite(v).all() for v in read(self.full / name).values()))
        for pool in read(self.full / "latest.pt")["pools"].values():
            self.assertEqual((pool["num_imgs"], len(pool["images"])), (3, 3))

    def test_only_training_arrays_opened(self):
        arrays = {Path(p).name for p in OPENED if p.endswith(".npy")}
        print("\n[opened arrays]", sorted(arrays))
        self.assertEqual(arrays, {"train_tho.npy", "train_he.npy"})

    def test_interrupted_and_resumed_equals_uninterrupted(self):
        out = self.root / "resumed"
        for stop in (3, 5, 0):
            random.seed(stop + 99)
            np.random.seed(stop + 99)
            torch.manual_seed(stop + 99)
            result = run(self.data, out, stop)
        self.assertTrue(result["completed"])
        self.assert_same_run(out, "stopped at 3 and 5, resumed")

    def test_ctrl_c_saves_and_resumes(self):
        out = self.root / "ctrl_c"

        def interrupt(call):
            if call == 4:
                os.kill(os.getpid(), signal.SIGINT)

        with patched_step(interrupt), self.assertRaises(KeyboardInterrupt):
            run(self.data, out)
        self.assertEqual(read(out / "latest.pt")["step"], 4)
        run(self.data, out)
        self.assert_same_run(out, "Ctrl+C at 4, resumed")

    def test_crash_then_damaged_checkpoint(self):
        out = self.root / "crash"

        def crash(call):
            if call == 6:
                raise RuntimeError("power cut")

        with patched_step(crash), self.assertRaisesRegex(RuntimeError, "power cut"):
            run(self.data, out, checkpoint_seconds=0.0)
        self.assertEqual(read(out / "latest.pt")["step"], 5)
        self.assertEqual(read(out / "latest_prev.pt")["step"], 4)
        whole = (out / "latest.pt").read_bytes()
        (out / "latest.pt").write_bytes(whole[: len(whole) // 2])
        run(self.data, out)
        self.assert_same_run(out, "crash at 6, latest damaged, resumed from 4")

    def test_all_checkpoints_damaged_stops(self):
        out = self.root / "damaged"
        out.mkdir()
        (out / "latest.pt").write_bytes(b"x")
        with self.assertRaisesRegex(RuntimeError, "Không đọc được checkpoint"):
            run(self.data, out)

    def test_non_finite_loss_keeps_last_good_checkpoint(self):
        out = self.root / "nan"
        run(self.data, out, 2)
        before = (out / "latest.pt").read_bytes()
        losses = {**self.result["last_losses"], "Gc": float("nan")}
        with mock.patch.object(GcGANTrainer, "step", return_value=losses):
            with self.assertRaisesRegex(FloatingPointError, "bước 3"):
                run(self.data, out)
        self.assertTrue((out / "loi_loss.json").is_file())
        state = read(out / "latest.pt")
        state["nets"]["netG_AB"]["model.1.weight"][0, 0, 0, 0] = float("inf")
        with self.assertRaises(FloatingPointError):
            checkpoint.save(out, state)
        self.assertEqual((out / "latest.pt").read_bytes(), before)

    def test_changed_settings_refused(self):
        changes = {"lr": 1e-4, "batch_size": 2, "total_steps": 100, "lambda_gc": 1.0, "geometry": "vflip", "seed": 1}
        for key, value in changes.items():
            with self.assertRaises(SettingsChangedError):
                training.verify_config({**settings.protocol(0), key: value}, 0)
        with self.assertRaises(SettingsChangedError):
            run(self.data, self.root / "refused", lr=1e-4)
        for kind in ("mps", "cuda"):
            with self.assertRaises(SettingsChangedError):
                training.run_options(0, torch.device(kind), {"batch_size": 2})
        with self.assertRaises(ValueError):
            adapter.get_protocol_config(5)

    def test_resume_with_other_settings_refused(self):
        with self.assertRaisesRegex(ValueError, "batch_size"):
            run(self.data, self.full, batch_size=1)

    def test_loader_leaves_global_random_state(self):
        before = torch.get_rng_state()
        next(iter(make_loader([torch.zeros(1)], 0, 1, "cpu")))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cropped_views_are_contiguous(self):
        x = torch.randn(2, 8, 16, 16)
        layers = [networks.Upsample(8), networks.Upsample(8, filt_size=3), networks.Downsample(8)]
        layers += [networks.Downsample(8, filt_size=1), networks.Downsample(8, filt_size=1, pad_off=1)]
        for function in (*layers, rot90_cw, rot90_ccw):
            self.assertTrue(function(x).is_contiguous())

    def test_every_convolution_gets_contiguous_tensors(self):
        seen, wrong = [], []

        def look(name, tensor):
            seen.append(name)
            if not tensor.is_contiguous():
                wrong.append(name)

        def watch(name):
            original = getattr(torch.nn.functional, name)

            def call(x, weight, *args, **kwargs):
                look(name, x)
                look(name, weight)
                y = original(x, weight, *args, **kwargs)
                look(name, y)
                if y.requires_grad:
                    y.register_hook(lambda grad: look(f"{name} backward", grad))
                return y

            return mock.patch.object(torch.nn.functional, name, call)

        with watch("conv2d"), watch("conv_transpose2d"):
            adapter.parity_tensors(torch.device("cpu"))
        kinds = {"conv2d", "conv_transpose2d", "conv2d backward", "conv_transpose2d backward"}
        self.assertEqual(set(seen), kinds)
        self.assertEqual(wrong, [])

    def test_probe_leaves_shared_input_unchanged(self):
        inputs = []
        original = device_probe._forward_backward

        def keep(function, x, device):
            inputs.append((x, x.clone()))
            return original(function, x, device)

        with mock.patch.object(device_probe, "_forward_backward", keep):
            self.assertTrue(probe(torch.device("cpu"))[0])
        self.assertGreater(len(inputs), 2)
        for x, before in inputs:
            self.assertIs(x, inputs[0][0])
            self.assertFalse(x.requires_grad)
            self.assertTrue(torch.equal(x, before))

    def test_probe_names_a_missing_operation(self):
        ok, messages, details = probe(torch.device("cpu"))
        self.assertTrue(ok, messages)
        self.assertEqual(max(details.values()), 0.0)
        with mock.patch("model_pkg.device_probe.rot90_cw", side_effect=NotImplementedError("missing")):
            ok, messages, _ = probe(torch.device("cpu"))
        self.assertFalse(ok)
        self.assertTrue(any("rot90_cw" in m for m in messages))
        with mock.patch("model_pkg.device_probe.relative_difference", side_effect=[0.0, float("nan")] + [0.0] * 20):
            self.assertFalse(probe(torch.device("cpu"))[0])

    def test_parity_tensors_repeat_and_leave_random_state(self):
        before = torch.get_rng_state()
        first, second = (adapter.parity_tensors(torch.device("cpu")) for _ in range(2))
        self.assertEqual(largest(first, second), 0.0)
        self.assertEqual({t.dtype for t in first.values()}, {torch.float32})
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_no_float64_reaches_the_device(self):
        trainer = GcGANTrainer(settings.protocol(0), "cpu")
        tensors = [t for n in checkpoint.NETS for t in getattr(trainer, n).state_dict().values()]
        tensors += list(trainer.criterionGAN.state_dict().values())
        self.assertEqual({t.dtype for t in tensors}, {torch.float32})

    def test_no_direct_accelerator_call(self):
        for path in (ROOT / "model_pkg").rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("torch.cuda.", text, path.name)
            self.assertNotIn("torch.mps.", text, path.name)

    @unittest.skipUnless(ORIGINAL and ORIGINAL_CUT, "needs GCGAN_ORIGINAL_TRAINER and GCGAN_ORIGINAL_CUT")
    def test_equals_original_trainer(self):
        spec = importlib.util.spec_from_file_location("original_gcgan", ORIGINAL)
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        history = []
        plain = original.GcGANTrainer.step

        def step(trainer, batch):
            history.append(plain(trainer, batch))
            return history[-1]

        out = self.root / "original"
        argv = [
            "x", "--repo", ORIGINAL_CUT, "--bank", str(self.data / "10X_full"), "--out", str(out),
            "--steps", str(STEPS), "--bs", "2", "--crop", "32", "--seed", "2026", "--pool-size", "3",
            "--milestone-every", "2", "--save-every", "100",
        ]
        with mock.patch.object(original.GcGANTrainer, "step", step), mock.patch.object(sys, "argv", argv):
            original.main()
        old, new = read(out / "latest.pt"), read(self.full / "latest.pt")
        mine = [{k: row[k] for k in history[0]} for row in rows(self.full)]
        gaps = {
            "losses": largest(history, mine),
            "G": largest(old["nets"]["G_AB"], new["nets"]["netG_AB"]),
            "D_B": largest(old["nets"]["D_B"], new["nets"]["netD_B"]),
            "D_gc_B": largest(old["nets"]["D_gc_B"], new["nets"]["netD_gc_B"]),
            "ema": largest(old["ema"], new["ema"]),
            "optimizers": largest(old["opts"], new["opts"]),
            "pools": max(largest(old[n], new["pools"][n]) for n in checkpoint.POOLS),
            "python_random": largest(old["py_rng"], new["rng"]["python"]),
            "exports": max(largest(read(out / n), read(self.full / n)) for n in EXPORTS),
        }
        print(f"\n[original trainer, {STEPS} steps] largest differences: {gaps}")
        self.assertEqual(max(gaps.values()), 0.0)


if __name__ == "__main__":
    unittest.main()

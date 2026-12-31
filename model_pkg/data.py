from pathlib import Path

import numpy as np
import torch


def apply_d4(tile, sym):
    k = sym & 3
    if k:
        tile = np.rot90(tile, k)
    if sym & 4:
        tile = tile[:, ::-1]
    return np.ascontiguousarray(tile)


class BankSteps(torch.utils.data.Dataset):
    def __init__(self, bank, steps, bs, crop, seed):
        self.paths = [Path(bank) / f"train_{d}.npy" for d in ("tho", "he")]
        self.steps, self.bs, self.crop, self.seed = steps, bs, crop, seed
        self.mm = None

    def __len__(self):
        return self.steps

    def check(self):
        for p in self.paths:
            if not p.is_file():
                raise FileNotFoundError(f"Missing training data file: {p.name}")
            mm = np.load(str(p), mmap_mode="r")
            if mm.dtype != np.uint8 or mm.ndim != 4 or mm.shape[3] != 3 or mm.shape[0] < 1:
                raise ValueError(f"{p.name} must be uint8 (N, H, W, 3), got {mm.dtype} {mm.shape}.")
            if min(mm.shape[1:3]) < self.crop:
                raise ValueError(f"{p.name} has frame size {mm.shape[1:3]} smaller than crop {self.crop}.")

    def __getitem__(self, step):
        if self.mm is None:
            self.mm = [np.load(str(p), mmap_mode="r") for p in self.paths]
        rng = np.random.default_rng([self.seed, step])
        out = []
        for mm in self.mm:
            n, h, w, _ = mm.shape
            batch = np.empty((self.bs, self.crop, self.crop, 3), np.uint8)
            for j in range(self.bs):
                i = int(rng.integers(n))
                y = int(rng.integers(h - self.crop + 1))
                x = int(rng.integers(w - self.crop + 1))
                tile = np.asarray(mm[i, y:y + self.crop, x:x + self.crop])
                batch[j] = apply_d4(tile, int(rng.integers(8)))
            t = torch.from_numpy(batch).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)
            out.append(t.contiguous())
        return {"A": out[0], "B": out[1]}


def make_loader(dataset, start, end, device):
    options = {"num_workers": 0}
    if torch.device(device).type == "cuda":
        options = {"num_workers": 2, "prefetch_factor": 8, "pin_memory": True}
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=None,
        sampler=range(start, end),
        generator=torch.Generator(),
        **options,
    )

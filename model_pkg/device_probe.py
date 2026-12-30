import numpy as np
import torch
import torch.nn.functional as F

from model_pkg import settings
from model_pkg.gcgan import GcGANTrainer, rot90_ccw, rot90_cw
from model_pkg.third_party.cut import networks
from shared.device_ops import relative_difference

OP_TOLERANCE = 1e-3


def _operations():
    return {
        "rot90_cw": rot90_cw,
        "rot90_ccw": rot90_ccw,
        "blur_downsample": lambda x: networks.Downsample(8).to(x.device)(x),
        "blur_upsample": lambda x: networks.Upsample(8).to(x.device)(x),
        "leaky_relu": lambda x: F.leaky_relu(x, 0.2),
    }


def _forward_backward(function, x, device):
    leaf = x.detach().clone().to(device).requires_grad_(True)
    y = function(leaf)
    out = [y.detach().cpu()]
    if y.requires_grad:
        y.square().sum().backward()
        out.append(leaf.grad.detach().cpu())
    return out


def _adam(device):
    generator = torch.Generator().manual_seed(1)
    p = torch.nn.Parameter(torch.randn(16, 8, 3, 3, generator=generator).to(device))
    opt = torch.optim.Adam([p], lr=2e-4, betas=(0.5, 0.999))
    for _ in range(3):
        opt.zero_grad()
        (p * p * torch.sign(p)).sum().backward()
        opt.step()
    return p.detach().cpu()


def parity_tensors(device):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        trainer = GcGANTrainer(settings.protocol(0), device)
    generator = torch.Generator().manual_seed(2)
    batch = {k: torch.rand(1, 3, 64, 64, generator=generator) * 2 - 1 for k in ("A", "B")}
    with torch.no_grad():
        out = {"output": trainer.netG_AB(batch["A"].to(device)).cpu()}
    out.update({f"loss_{k}": torch.tensor(v, dtype=torch.float32) for k, v in trainer.step(batch).items()})
    for name in ("netG_AB", "netD_B", "netD_gc_B"):
        norms = [p.grad.norm() for p in getattr(trainer, name).parameters()]
        out[f"grad_norms_{name}"] = torch.stack(norms).cpu()
    return out


def probe(device):
    messages, details, ok = [], {}, True
    cpu = torch.device("cpu")
    x = torch.randn(2, 8, 32, 32, generator=torch.Generator().manual_seed(3))
    checks = {
        name: lambda d, f=function: _forward_backward(f, x, d) for name, function in _operations().items()
    }
    checks["adam"] = lambda d: [_adam(d)]
    for name, function in checks.items():
        try:
            gap = float(np.max([relative_difference(a, b) for a, b in zip(function(device), function(cpu))]))
        except (NotImplementedError, RuntimeError, TypeError) as exc:
            ok = False
            messages.append(f"LỖI: phép tính '{name}' không chạy được trên {device.type}: {str(exc)[:300]}")
            continue
        details[name] = gap
        if not gap <= OP_TOLERANCE:
            ok = False
            messages.append(f"LỖI: phép tính '{name}' trên {device.type} lệch CPU {gap:.2e} (cho phép {OP_TOLERANCE:.0e}).")
    if ok:
        messages.append(
            f"ĐẠT: {len(checks)} phép tính trên {device.type} khớp CPU, lệch lớn nhất {max(details.values()):.1e}."
        )
    return ok, messages, details

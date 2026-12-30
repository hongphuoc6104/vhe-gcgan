import argparse
import itertools
from collections import OrderedDict

import torch

from model_pkg.third_party.cut import networks
from model_pkg.third_party.cut.image_pool import ImagePool


def rot90_cw(x):
    return torch.rot90(x, k=-1, dims=(2, 3)).contiguous()


def rot90_ccw(x):
    return torch.rot90(x, k=1, dims=(2, 3)).contiguous()


def lr_at(step, total, base):
    half = total // 2
    return base if step < half else base * max(0.0, 1.0 - (step - half) / float(total - half))


def init_ema(net, device):
    return OrderedDict((k, v.detach().to(device=device).clone()) for k, v in net.state_dict().items())


@torch.no_grad()
def update_ema(ema, net, decay):
    for k, v in net.state_dict().items():
        src = v.detach()
        dst = ema[k]
        if dst.is_floating_point():
            dst.mul_(decay).add_(src, alpha=1.0 - decay)
        else:
            dst.copy_(src)


class GcGANTrainer:
    def __init__(self, cfg, device):
        self.device = torch.device(device)
        self.lambda_G = float(cfg["lambda_G"])
        self.lambda_AB = float(cfg["lambda_AB"])
        self.lambda_gc = float(cfg["lambda_gc"])
        self.identity = float(cfg["identity"])
        lr = float(cfg["lr"])
        betas = (float(cfg["beta1"]), float(cfg["beta2"]))
        opt = argparse.Namespace(stylegan2_G_num_downsampling=cfg["stylegan2_G_num_downsampling"])
        self.netG_AB = networks.define_G(
            3, 3, cfg["ngf"], cfg["netG"], cfg["norm"], cfg["use_dropout"], cfg["init_type"], cfg["init_gain"],
            cfg["no_antialias"], cfg["no_antialias_up"], [], opt
        ).to(self.device)
        self.netD_B = self._make_d(cfg, opt)
        self.netD_gc_B = self._make_d(cfg, opt)
        self.criterionGAN = networks.GANLoss(cfg["gan_mode"]).to(self.device)
        self.criterionGc = torch.nn.L1Loss().to(self.device)
        self.criterionIdt = torch.nn.L1Loss().to(self.device)
        self.fake_B_pool = ImagePool(int(cfg["pool_size"]))
        self.fake_gc_B_pool = ImagePool(int(cfg["pool_size"]))
        self.opt_G = torch.optim.Adam(self.netG_AB.parameters(), lr=lr, betas=betas)
        self.opt_D = torch.optim.Adam(
            itertools.chain(self.netD_B.parameters(), self.netD_gc_B.parameters()), lr=lr, betas=betas
        )
        self.optimizers = [self.opt_G, self.opt_D]

    def _make_d(self, cfg, opt):
        return networks.define_D(
            3, cfg["ndf"], cfg["netD"], cfg["n_layers_D"], cfg["norm"], cfg["init_type"], cfg["init_gain"],
            cfg["no_antialias"], [], opt
        ).to(self.device)

    @staticmethod
    def set_requires_grad(nets, requires_grad):
        for net in nets:
            for param in net.parameters():
                param.requires_grad = requires_grad

    def set_lr(self, lr):
        for opt in self.optimizers:
            for group in opt.param_groups:
                group["lr"] = lr

    def compute_g_losses(self, real_A, real_B, real_gc_A, real_gc_B):
        fake_B = self.netG_AB(real_A)
        fake_gc_B = self.netG_AB(real_gc_A)
        loss_G_AB = self.criterionGAN(self.netD_B(fake_B), True) * self.lambda_G
        loss_G_gc_AB = self.criterionGAN(self.netD_gc_B(fake_gc_B), True) * self.lambda_G
        ab_gt = rot90_ccw(fake_gc_B.detach())
        ab_gc_gt = rot90_cw(fake_B.detach())
        loss_gc = (self.criterionGc(fake_B, ab_gt) + self.criterionGc(fake_gc_B, ab_gc_gt)) * (
            self.lambda_AB * self.lambda_gc
        )
        idt_B = self.netG_AB(real_B)
        loss_idt = self.criterionIdt(idt_B, real_B) * (self.lambda_AB * self.identity)
        idt_gc_B = self.netG_AB(real_gc_B)
        loss_idt_gc = self.criterionIdt(idt_gc_B, real_gc_B) * (self.lambda_AB * self.identity)
        loss_G = loss_G_AB + loss_G_gc_AB + loss_gc + loss_idt + loss_idt_gc
        loss_map = {
            "G_AB": loss_G_AB,
            "G_gc_AB": loss_G_gc_AB,
            "Gc": loss_gc,
            "idt": loss_idt,
            "idt_gc": loss_idt_gc,
            "G": loss_G,
        }
        return loss_G, loss_map, fake_B, fake_gc_B

    def compute_d_losses(self, real_B, real_gc_B, fake_B_det, fake_gc_B_det):
        fake_B_buf = self.fake_B_pool.query(fake_B_det)
        fake_gc_B_buf = self.fake_gc_B_pool.query(fake_gc_B_det)
        loss_D_B = 0.5 * (
            self.criterionGAN(self.netD_B(real_B), True)
            + self.criterionGAN(self.netD_B(fake_B_buf.detach()), False)
        )
        loss_D_gc_B = 0.5 * (
            self.criterionGAN(self.netD_gc_B(real_gc_B), True)
            + self.criterionGAN(self.netD_gc_B(fake_gc_B_buf.detach()), False)
        )
        loss_D = loss_D_B + loss_D_gc_B
        return loss_D, {"D_B": loss_D_B, "D_gc_B": loss_D_gc_B, "D": loss_D}

    def step(self, batch):
        non_blocking = self.device.type == "cuda"
        real_A = batch["A"].to(self.device, non_blocking=non_blocking)
        real_B = batch["B"].to(self.device, non_blocking=non_blocking)
        real_gc_A = rot90_cw(real_A)
        real_gc_B = rot90_cw(real_B)
        self.set_requires_grad([self.netD_B, self.netD_gc_B], False)
        self.opt_G.zero_grad()
        loss_G, g_losses, fake_B, fake_gc_B = self.compute_g_losses(real_A, real_B, real_gc_A, real_gc_B)
        loss_G.backward()
        self.opt_G.step()
        fake_B_det = fake_B.detach()
        fake_gc_B_det = fake_gc_B.detach()
        self.set_requires_grad([self.netD_B, self.netD_gc_B], True)
        self.opt_D.zero_grad()
        loss_D, d_losses = self.compute_d_losses(real_B, real_gc_B, fake_B_det, fake_gc_B_det)
        loss_D.backward()
        self.opt_D.step()
        return {k: v.detach().item() for k, v in {**g_losses, **d_losses}.items()}

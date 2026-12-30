import copy

PACKAGE_NAME = "vhe-gcgan"
MODEL_FAMILY = "gcgan_matched"

TOTAL_STEPS = 41000
MILESTONES = (10250, 20500, 30750, 41000)
SAVE_EVERY = 500
CHECKPOINT_SECONDS = 1200.0
LOG_EVERY = 50

FROZEN = {
    "model": "gc_gan_share",
    "implementation": "reimplementation_with_cut_network_blocks",
    "total_steps": TOTAL_STEPS,
    "batch_size": 4,
    "crop": 384,
    "precision": "float32",
    "augmentation": "d4",
    "input_range": "uint8/127.5-1",
    "geometry": "rot90_cw",
    "netG": "resnet_9blocks",
    "netD": "basic",
    "ngf": 64,
    "ndf": 64,
    "n_layers_D": 3,
    "norm": "instance",
    "init_type": "xavier",
    "init_gain": 0.02,
    "use_dropout": False,
    "no_antialias": False,
    "no_antialias_up": False,
    "stylegan2_G_num_downsampling": 1,
    "gan_mode": "lsgan",
    "lambda_G": 1.0,
    "lambda_AB": 10.0,
    "lambda_gc": 2.0,
    "identity": 0.5,
    "pool_size": 50,
    "optimizer": "adam",
    "lr": 2e-4,
    "beta1": 0.5,
    "beta2": 0.999,
    "lr_schedule": "constant_first_half_then_linear_to_zero",
    "ema_decay": 0.999,
    "milestones": list(MILESTONES),
    "exports": ["ema", "raw"],
}


def protocol(fold):
    if type(fold) is not int or fold not in range(5):
        raise ValueError(f"fold phải là số nguyên từ 0 đến 4, nhận {fold!r}.")
    out = copy.deepcopy(FROZEN)
    out.update({"fold": fold, "seed": 2026 + fold})
    return out


def milestone_names(milestones=MILESTONES):
    return [f"gen_{n:06d}_{kind}.pt" for n in milestones for kind in ("ema", "raw")]

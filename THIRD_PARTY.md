# Third-party code and work

## CUT (Contrastive Unpaired Translation)

- Source: https://github.com/taesungp/contrastive-unpaired-translation
- Authors: Taesung Park and Jun-Yan Zhu, 2020
- License: BSD 2-Clause. The full original license file, including notices for CycleGAN, pix2pix, DCGAN, and StyleGAN2, is kept in `model_pkg/third_party/cut/LICENSE`.
- Used here: `networks.py` and `image_pool.py` under `model_pkg/third_party/cut`.
- Changes: kept only the network blocks used by this model; removed comments and device-index selection; added `.contiguous()` to cropped outputs in `Downsample` and `Upsample` because Apple MPS convolutions produced incorrect outputs on non-contiguous tensors (values are unchanged). Mathematical operations are unchanged. StyleGAN2 networks are not included.

## GcGAN

- Paper: H. Fu, M. Gong, C. Wang, K. Batmanghelich, K. Zhang, D. Tao. Geometry-Consistent Generative Adversarial Networks for One-Sided Unsupervised Domain Mapping. CVPR 2019. https://arxiv.org/abs/1809.05852
- Upstream repository: https://github.com/hufu6371/GcGAN
- License: upstream repository has no license file; its README states the code is for research use only.
- Used here: method and loss formulation re-implemented in `model_pkg/gcgan.py`. No source file from the upstream repository is included.

## Python packages

Packages in `requirements.lock` are installed from PyPI under their respective licenses.

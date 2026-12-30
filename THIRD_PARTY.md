# Mã nguồn và công trình của bên thứ ba

## CUT (Contrastive Unpaired Translation)

- Nguồn: https://github.com/taesungp/contrastive-unpaired-translation
- Tác giả: Taesung Park và Jun-Yan Zhu, 2020
- Giấy phép: BSD 2 điều khoản. Bản gốc đầy đủ, gồm cả phần của CycleGAN, pix2pix, DCGAN và StyleGAN2: `model_pkg/third_party/cut/LICENSE`
- Dùng trong gói: `networks.py` và `image_pool.py` trong `model_pkg/third_party/cut`
- Thay đổi: chỉ giữ các lớp mạng được dùng, bỏ chú thích và phần chọn GPU. Trong `Downsample` và `Upsample`, thêm `.contiguous()` cho kết quả bị cắt, vì tích chập trên GPU Apple tính sai với mảng không liền khối; giá trị không đổi. Công thức tính giữ nguyên. Không có mã StyleGAN2 trong gói.

## GcGAN

- Bài báo: H. Fu, M. Gong, C. Wang, K. Batmanghelich, K. Zhang, D. Tao. Geometry-Consistent Generative Adversarial Networks for One-Sided Unsupervised Domain Mapping. CVPR 2019. https://arxiv.org/abs/1809.05852
- Mã gốc: https://github.com/hufu6371/GcGAN
- Giấy phép: kho gốc không có tệp giấy phép; README của kho ghi mã chỉ dùng cho nghiên cứu.
- Dùng trong gói: phương pháp và công thức hàm mất mát, được cài đặt lại trong `model_pkg/gcgan.py`. Gói không kèm tệp nào của kho gốc.

## Thư viện Python

Các thư viện trong `requirements.lock` được cài từ PyPI theo giấy phép riêng của từng thư viện.

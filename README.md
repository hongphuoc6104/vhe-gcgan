# vhe-gcgan

Nhuộm H&E ảo sinh thiết tiêu hóa (Virtual H&E GI). Gói này train mô hình GcGAN trên 5 fold.

## Mô hình

GcGAN đổi ảnh chưa nhuộm thành ảnh H&E mà không cần ảnh ghép cặp. Khi ảnh đầu vào xoay 90 độ, ảnh kết quả cũng phải xoay theo.

Đây là **bản cài đặt lại GcGAN, dùng các khối mạng của CUT**, không phải mã gốc của GcGAN. Nguồn và giấy phép: [THIRD_PARTY.md](THIRD_PARTY.md).

Thiết lập đã khóa và giống nhau ở cả 5 fold: 41.000 bước, batch 4, ảnh 384 x 384, float32. Chương trình từ chối chạy nếu thiết lập bị đổi.

## Máy cần có

- Mac Studio chip Apple, macOS 14 trở lên, Python 3.12 bản arm64.
- Đĩa trống khoảng 150 GB cho dữ liệu 5 fold, tính cả tệp tải về (bốn gói dùng chung), cộng 10 GB cho kết quả của gói này.
- Bộ nhớ: trên GPU A100, mô hình này dùng cao nhất khoảng 23 GB. macOS chỉ cho GPU dùng một phần RAM, nên:

| RAM của Mac | Train được không |
|---|---|
| 32 GB | Không đủ. Không giảm batch để chạy cho vừa. |
| 64 GB | Đủ cho riêng mô hình này. |
| 96 GB | Đủ cho mô hình này, còn dư. Không đủ cho cả bốn mô hình cùng lúc. |
| 256 GB | Đủ cho cả bốn mô hình cùng lúc (tổng ước tính khoảng 170 GB). |

Mức bộ nhớ trên Mac chưa được đo, có thể khác A100. Lệnh kiểm tra bên dưới sẽ báo số thật.

Trên A100, một fold mất 5,6 giờ. Thời gian trên Mac chưa được đo; lệnh kiểm tra sẽ ước tính.

Máy Mac ít bộ nhớ (16 đến 24 GB) chỉ dùng để thử mã: làm theo [THU_TREN_MAC_IT_BO_NHO.md](THU_TREN_MAC_IT_BO_NHO.md), không theo các bước dưới đây.

## Cài đặt

Đặt bốn gói cạnh nhau trong cùng một thư mục để dùng chung dữ liệu. Mỗi gói có môi trường riêng.

Trên trang GitHub của gói, bấm **Code** để lấy địa chỉ, rồi thay vào `DIA_CHI_GOI`:

```bash
git clone DIA_CHI_GOI
cd vhe-gcgan
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
```

Mỗi lần mở cửa sổ Terminal mới, vào thư mục này và chạy lại `source .venv/bin/activate`.

## Kiểm tra máy

Chạy được ngay, chưa cần dữ liệu:

```bash
python kiem_tra.py --gia-lap
```

Lệnh này kiểm tra phép tính trên GPU, train thử vài bước, dừng, chạy tiếp và ước tính thời gian. Chỉ train khi thấy `KẾT LUẬN: ĐẠT`. Nếu chưa đạt, gửi lại tệp `logs/kiem_tra.json`.

## Tải dữ liệu

1. Mở Google Drive bằng tài khoản Google đã nhận chia sẻ, vào **Được chia sẻ với tôi**, mở thư mục `Virtual_HE_GI`.
2. Tải cả thư mục về máy. Google có thể tách thành nhiều tệp zip: tải hết, không cần giải nén, để nguyên trong `Downloads`.
3. Khi tải xong, chạy:

```bash
python tai_du_lieu.py
python kiem_tra.py
```

Lệnh đầu tự tìm dữ liệu trong `Downloads` hoặc trong Google Drive cài trên máy, đối chiếu với `SHA256SUMS.txt`, rồi giải nén vào `../vhe-data`. Bốn gói dùng chung thư mục này nên chỉ làm một lần, mỗi fold mất vài phút. Nếu còn thiếu, lệnh in rõ thiếu fold nào; tải thêm rồi chạy lại. Nếu để dữ liệu ở chỗ khác: `python tai_du_lieu.py --tu ĐƯỜNG_DẪN`.

Tệp tải về không bị sửa hay xóa; khi cả 5 fold đã `ĐẠT` có thể tự xóa để lấy lại đĩa. Dữ liệu chỉ có phần train và val, không có ảnh test. Xin không chia sẻ dữ liệu.

## Train

Cả 5 fold, lần lượt:

```bash
python chay_tat_ca.py
```

Chỉ một fold (0 đến 4):

```bash
python train.py --fold 0
```

**Train bốn mô hình cùng lúc:** mở bốn cửa sổ Terminal, mỗi cửa sổ vào một gói và chạy `python chay_tat_ca.py`. Bốn mô hình chia nhau một GPU, nên mỗi mô hình chạy lâu hơn so với khi chạy riêng.

## Chạy tiếp khi bị ngắt

Chạy lại đúng lệnh cũ. Fold đã xong được bỏ qua, fold dở chạy tiếp từ lần lưu gần nhất.

- Muốn dừng: nhấn `Ctrl+C` một lần và chờ dòng `Đã lưu ở bước ...`.
- Máy tự lưu sau mỗi 500 bước, và lưu ngay khi đã quá 20 phút kể từ lần trước.
- Không sửa mã, không cập nhật gói và không xóa thư mục `runs` khi chưa train xong.

## Gửi kết quả về

```bash
for f in 0 1 2 3 4; do python dong_goi_ket_qua.py --fold $f; done
```

Gửi lại toàn bộ thư mục `results`. Mỗi fold có 8 bộ sinh: bước 10.250, 20.500, 30.750 và 41.000, mỗi bước gồm bản trung bình trượt (`ema`) và bản hiện tại (`raw`). Nhóm sẽ tự chọn bản và chấm điểm.

## Lỗi thường gặp

| Thông báo | Cách xử lý |
|---|---|
| `Không tìm thấy GPU` | Python không phải bản arm64. Cài Python 3.12 cho chip Apple rồi tạo lại `.venv`. |
| `Sai phiên bản thư viện` | Kích hoạt `.venv`, chạy lại `python -m pip install -r requirements.lock`. |
| `phép tính ... không chạy được trên mps` | Cập nhật macOS rồi kiểm tra lại. Nếu vẫn lỗi, gửi `logs/kiem_tra.json`. |
| `out of memory` | Đóng ứng dụng khác hoặc train ít mô hình hơn cùng lúc, rồi chạy lại. Không giảm batch. |
| `THIẾU DỮ LIỆU` | Tải nốt các fold được nêu trong thông báo từ thư mục Drive, rồi chạy lại. |
| `loss không hữu hạn (NaN/Inf)` | Chương trình đã dừng và giữ bản lưu tốt gần nhất. Không đổi thiết lập. Gửi `log.jsonl` và `loi_loss.json` trong `runs/fold_N`. |
| `Không đọc được checkpoint nào` | Kiểm tra ổ đĩa. Không xóa gì, hãy báo cho nhóm. |
| `đang được train ở một cửa sổ khác` | Fold này đang chạy ở cửa sổ khác. Đóng một trong hai. |

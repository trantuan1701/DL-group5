# Deep Learning - Group 5

Task 2 dự báo năm giá trị nhiệt độ tiếp theo từ chuỗi dữ liệu Weather.
Task 3 nhận dạng chuỗi chữ số từ ảnh SVHN Full Numbers.

## Cài đặt

Chạy từ thư mục `DL-group5/` với Python 3.10 hoặc 3.11.

```bash
python -m pip install -r requirements.txt
```

## Task 2 - Dự báo nhiệt độ

| Mô hình | Lệnh chạy |
| --- | --- |
| GRU Encoder–Decoder | `python src/task2/gru.py` |
| LSTM Encoder–Decoder | `python src/task2/lstm.py` |
| LSTM + cross-attention | `python src/task2/lstm_attention.py` |
| Persistence | `python src/task2/persistence.py` |
| Ridge Regression | `python src/task2/ridge.py` |

Các script tải những file Weather cần cho mô hình vào `data/task2/` từ revision `65fe2e6` nếu máy chưa có.
Persistence chỉ đọc test, còn Ridge đọc train và test.
Ba mô hình học sâu dự báo độ thay đổi so với nhiệt độ cuối cửa sổ.
Cả năm mô hình được chấm điểm trên cùng 10.392 cửa sổ test, với nhiệt độ quy đổi về °C.
Riêng LSTM + cross-attention lưu thêm `calibrated.keras`, hiệu chỉnh từ sai lệch từng bước trên validation.

## Task 3 - Nhận dạng số nhà

| Mô hình | Lệnh chạy |
| --- | --- |
| CNN + LSTM | `python src/task3/cnn_lstm.py` |
| CNN + GRU | `python src/task3/cnn_gru.py` |
| CNN + BiLSTM encoder + LSTM decoder | `python src/task3/cnn_bilstm.py` |
| CNN + LSTM + dot-product attention | `python src/task3/cnn_lstm_attention.py` |
| Deep CNN + Transformer | `python src/task3/cnn_transformer.py` |

Giải nén `train.tar.gz` và `test.tar.gz` của SVHN Full Numbers vào `data/task3/`.
Mỗi thư mục `train/` và `test/` cần có ảnh PNG và `digitStruct.mat`.

Bốn mô hình dùng RNN chạy bản `base`.
CNN + Transformer dùng kiến trúc `deep_cnn` trong báo cáo.
Các mô hình học với teacher forcing và tự sinh chuỗi khi chấm điểm.

## Cấu hình và kết quả

Chỉnh các biến áp dụng cho từng mô hình ở đầu chính file đó.
Ví dụ, đặt `EPOCHS = 1` để chạy nhanh hoặc đổi `SEED` từ `42` sang `123` hoặc `2026` để chạy lại Task 2.
`DEVICE = None` để TensorFlow tự chọn thiết bị. Đặt `"/CPU:0"` hoặc `"/GPU:0"` để chọn cụ thể.
Ridge mặc định dùng CPU và tính toán với `float64`.

Mỗi lần chạy tạo một thư mục riêng trong `results/task2/<mô-hình>/` hoặc `results/task3/<mô-hình>/`.
Thư mục chứa `metrics.json`, CSV dự báo và `model.keras` đối với mô hình được fit.
Task 3 lưu CSV riêng cho train, validation và test.

Để chạy trên Kaggle, chọn tên file mô hình trong [notebook Task 2](notebooks/task2_kaggle.ipynb) hoặc [notebook Task 3](notebooks/task3_kaggle.ipynb).
Hai notebook gọi cùng các file Python như lệnh ở trên.

## Kiểm tra và tái lập thí nghiệm cũ

```bash
python -m pytest -q
```

Commit `30c7715` lưu mã và cấu hình của benchmark, pilot, các mô hình ngoài phạm vi báo cáo và các biến thể Task 3.
Dùng một checkout riêng tại commit đó để chạy các lệnh trong [hướng dẫn bàn giao Task 2](report/task2_handoff.md) và các báo cáo thí nghiệm cũ.

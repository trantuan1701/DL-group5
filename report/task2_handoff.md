# Bàn giao Task 2

Các lệnh tái lập thí nghiệm bên dưới dùng checkout tại commit `30c7715`.
Ở bản hiện tại, xem [lệnh chạy từng mô hình](../README.md#task-2---dự-báo-nhiệt-độ).

Dùng bảng trong báo cáo chính khi tổng hợp kết quả. CSV chứa cả bốn metric theo từng bước và gộp trên cùng 10.392 cửa sổ test. [Báo cáo Task 2](task2_attention.md#kết-quả-test) · [CSV kết quả](task2_test_metrics.csv)

## Giải nén gói bàn giao

Gói `task2-member-b-final.zip` do thành viên B lưu tại `results/task2/handoff/`. Gói gồm checkpoint Keras và cấu hình JSON của cả ba seed cho từng họ, checkpoint Linear, CSV từng seed và bảng tổng hợp. Thư mục `checkpoints/lstm_attention_scheduled/` lưu checkpoint attention trước hiệu chỉnh để có thể tái tạo các bản đã hiệu chỉnh.

Đặt file ZIP vào `results/task2/handoff/`, rồi chạy lệnh sau từ gốc repo.

```bash
unzip results/task2/handoff/task2-member-b-final.zip -d results/task2
```

## Đánh giá lại trên GPU

Truyền `--align-window 144` để ba họ dùng cùng các mốc đích, kể cả LSTM có cửa sổ 72. `--download-data` tải bản Weather đã ghim trong mã nguồn. Ví dụ sau dùng checkpoint attention đã hiệu chỉnh của seed 2026.

```bash
python -m src.task2.evaluate \
  --checkpoint results/task2/task2-member-b-final/checkpoints/lstm_attention_calibrated/lstm_attention_L144_seed2026.keras \
  --data-dir data/task2 --download-data --align-window 144 --device /GPU:0 \
  --output-dir results/task2/recheck/attention-seed2026
```

Để tái tạo attention đã hiệu chỉnh, dùng checkpoint cùng seed trong `checkpoints/lstm_attention_scheduled/` và thêm `--calibrated-checkpoint đường_dẫn_mới.keras`. Script ước lượng sai lệch từng bước trên validation trước khi đánh giá test.

## Chạy lại từ đầu trên Kaggle

[Notebook trong repo](../notebooks/task2_kaggle.ipynb) chứa phần clone bằng `GITHUB_TOKEN` và cài dependencies. [Kaggle phiên bản 16](https://www.kaggle.com/code/ltl1603/dl-group5-task2-member-b?scriptVersionId=374748976) ghi lại các lượt cuối dùng lịch giảm learning rate. Để chạy lại ba họ, tạo CSV và gọi script từ gốc repo trên Kaggle GPU.

```bash
cat > /kaggle/working/task2-finalists.csv <<'CSV'
model,architecture
gru,scheduled
lstm,scheduled
lstm_attention,scheduled
CSV
for seed in 42 123 2026; do
  python -m src.task2.architecture_benchmark --seed "$seed" \
    --confirm /kaggle/working/task2-finalists.csv \
    --runs-dir /kaggle/working/task2-final/member-b || exit 1
done
python -m src.task2.linear_baseline --runs-dir /kaggle/working/task2-linear/member-b
```

# Phát hiện 82 lớp biển báo giao thông Việt Nam trên CPU — Nhánh V2

Nhánh **V2** kế thừa mốc **V1.0** (4 mô hình YOLO chuẩn + lượng tử hóa OpenVINO INT8) để thử nghiệm **cải tiến kiến trúc, hàm mất mát và pipeline video** nhằm giải quyết bài toán **biển báo nhỏ, ở xa trên video hành trình thực tế**.

---

## 1. Bối cảnh từ V1.0 → Mục tiêu V2

Ở **V1.0** (tag `v1.0` trên nhánh `main`), `YOLO26n OpenVINO INT8` (640×640, 3,20 MiB) đạt `91,52% mAP@50` trên ảnh tĩnh 82 lớp và `46–66 FPS` luồng video CPU, nhưng khi chạy trên video thực tế lại bỏ sót nặng biển nhỏ/xa (`8/34` chuỗi thao trường, `7/14` chuỗi ban đêm, `20/72` chuỗi RoadBuddy A).

Nhánh **V2** triển khai 3 giai đoạn nâng cấp:
1. **Thử nghiệm kiến trúc & hàm mất mát (PA1 v1/v2):** So sánh `NWD`, `SA-NWD`, `SlideLoss`, `Class-Balanced`, `SPD-Conv` và kiến trúc 4 mức **`P2–P5`** (`configs/models/yolo26n_pa1*.yaml`, `src/custom_losses.py`).
2. **Nhánh Video PA1 (`PA1 epoch 6` + bộ xác minh FP16):** Tinh chỉnh biển nhỏ (`src/prepare_small_signs.py`), chạy đầu vào **960×544 OpenVINO INT8** kết hợp bộ phân loại xác minh **FP16 40×40** (`src/sign_verifier.py`), đổi lớp ≥ 0,80 và NMS 0,50 (`runs/generalization/video_selected.json`).
3. **Hướng kiến trúc tiếp theo (`GatedP2`):** Thay phép nối trực tiếp tại lớp 18 (P2–P3) bằng cổng trọng số theo vị trí (`runs/generalization/v2/20261223/small_signs/gated_p2.py`, chỉ tăng 129 tham số) để phát hiện sớm hơn nhóm biển **8 đến < 16 px** ngay từ khung đầu tiên; đối chứng A/B công bằng (`train_ab.py`) khi đủ dữ liệu Việt Nam đã kiểm định.

---

## 2. Kết quả hiện có trên nhánh V2

### A. So sánh ảnh tĩnh & 27 cấu hình CPU (`YOLO26n` gốc vs 5 biến thể PA1)
- Sửa hàm mất mát (`NWD`, `SA-NWD`, `SlideLoss`, `CB`) và `SPD-Conv` **không vượt `YOLO26n` gốc** trên ảnh tĩnh → loại bỏ.
- Kiến trúc 4 mức **`PA1 P2–P5`** (giữ loss gốc, chỉ thêm tầng `P2`) đạt `0,7376 mAP@50–95` trên ảnh tĩnh và **nhân đôi tỷ lệ bắt chuỗi trên video thao trường** (`8 → 16/34` ngay cả trước khi tinh chỉnh thêm) → chọn làm nền cho nhánh video.

![Biên Pareto 27 cấu hình CPU](reports/benchmark/pareto_frontier.png)

![Phân rã thời gian xử lý và độ chính xác sau lượng tử hóa](reports/benchmark/quantization_latency_breakdown.png)

### B. Kết quả Video PA1 (960×544 INT8 + xác minh FP16, 4,42 MiB, ngưỡng 0,275)

| Bộ video thử nghiệm | `YOLO26n INT8` (V1, 640) | **PA1 epoch 6 + xác minh FP16** | Ghi chú |
|---|---:|---:|---|
| Thao trường (phát triển, 156 khung) | 8/34 · P 34,0% | **28/34 (82,4%) · P 93,3%** · 35,7 FPS | Recall hộp 8–16 px: `32,14%` |
| Camera đêm (phát triển, 168 khung) | 7/14 · P 34,1% | **13/14 (92,9%) · P 85,3%** · 36,9 FPS | Recall hộp 8–16 px: `20,00%` |
| RoadBuddy A (29 MP4, 203 khung) | 20/72 · P 52,4% | **49/72 (68,1%) · P 67,4% · 21,0 FPS** | Chưa đạt mục tiêu ≥ 80% / ≥ 30 FPS |
| RoadBuddy B (25 MP4, 175 khung) | 31/71 · P 68,0% | **58/71 (81,7%) · P 89,8% · 15,6 FPS** | 21/25 clip chung nhóm ngày/camera với A |

- **Thử nghiệm hậu xử lý sau PA1:** Xác nhận 3 khung (`Sequence`) + phân biệt cặp 23/24 (`Pair`) tăng RoadBuddy A lên `56/72` (`P 67,65%`) nhưng không đổi B (`58/71`); `CLAHE` 5 khung tăng mưa PHENIKAA lên `4/4` nhưng gây hồi quy trên 3 tập cũ → **không bật mặc định**.
- **Nút thắt cho `GatedP2`:** Trên 12 chuỗi bắt đầu bằng biển cỡ 8–16 px, PA1 chỉ nhận đúng **1/12 ngay ở khung có nhãn đầu tiên** (đa số hộp bỏ sót do mất hẳn ứng viên định vị). Nguyên mẫu `GatedP2` (`2.669.297` tham số vs `2.669.168` của PA1) đã pass kiểm tra gradient và OpenVINO FP32 (`sai số < 1e-6`), hiện dừng trước GPU chờ đủ dữ liệu & chuyến test độc lập tại Việt Nam.

---

## 3. Thành phần bổ sung so với `v1.0`

- `configs/models/`: 3 kiến trúc thử nghiệm `yolo26n_pa1_spd.yaml`, `yolo26n_pa1_p2.yaml`, `yolo26n_pa1v2_p2p5.yaml`.
- `src/`: thêm `custom_losses.py`, `sign_verifier.py`, `prepare_small_signs.py`, `evaluate_routes.py`, `compare_video.py`, `rescore_v1.py`, và tùy chọn **PA1 INT8 + xác minh FP16** trong `app_streamlit.py`.
- `runs/generalization/`: mã đánh giá RoadBuddy/PHENIKAA/Sequence/CLAHE, manifest `video_selected.json` và bộ công cụ V2 (`runs/generalization/v2/20261223/`, gồm `gated_p2.py`, `train_ab.py`, `training/check.py`).
- `reports/benchmark/`: thêm bản 27 cấu hình và 3 CSV chốt PA1 (`roadbuddy_a_video_accuracy.csv`, `roadbuddy_b_video_accuracy.csv`, `video_selected_dev.csv`).

---

## 4. Lệnh kiểm thử & kiểm tra nguyên mẫu V2

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
$env:YOLO_OFFLINE = "true"
$env:NO_ALBUMENTATIONS_UPDATE = "1"

# 1. Chạy đủ 38 unit test (gồm V1 + PA1 + bộ xác minh)
& $py -B -m unittest discover -s tests -v

# 2. Kiểm tra nguyên mẫu huấn luyện đối chứng A/B (PA1 vs PA1 + GatedP2)
& $py -B runs\generalization\v2\20261223\ab_01\trainer\train_ab.py --weights runs\generalization\p2p5_epoch6.pt --check

# 3. Kiểm tra cổng dữ liệu trước huấn luyện GPU
& $py -B runs\generalization\v2\20261223\training\check.py

# 4. Mở Streamlit (chọn "Video thử nghiệm · PA1 INT8 + xác minh FP16" ở Mô hình Phải)
.\.venv\Scripts\streamlit.exe run src\app_streamlit.py --server.headless true --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false --server.maxUploadSize 512
```

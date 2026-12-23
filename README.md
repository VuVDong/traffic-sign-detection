# Phát hiện 82 lớp biển báo giao thông Việt Nam trên CPU

Hệ thống phát hiện **82 lớp biển báo giao thông Việt Nam** tối ưu chạy trực tiếp trên **CPU laptop** bằng lượng tử hóa OpenVINO INT8, kèm ứng dụng đối chứng Streamlit.

---

## 1. Mục tiêu

- **Kiểm soát dữ liệu:** Loại bỏ rò rỉ trùng cảnh giữa `train/val/test`, chuẩn hóa 82 lớp tiếng Việt và kiểm chứng tắt lật ngang (`fliplr=0.0`) để bảo vệ 20 lớp nhạy hướng.
- **Tối ưu triển khai CPU:** So sánh 4 mô hình YOLO chuẩn (`YOLO11n`, `YOLO11s`, `YOLO26n`, `YOLO26s`) trên **22 cấu hình** lượng tử hóa (PyTorch FP32, ONNX FP32/INT8, OpenVINO FP16/INT8/INT8 mixed) để giảm dung lượng, tăng FPS mà vẫn giữ độ chính xác trên biển nhỏ (`AP_S`).

---

## 2. Công nghệ & Dữ liệu

- **Dữ liệu:** [Traffic-sign-detection-VietNam](https://huggingface.co/datasets/star092304/Traffic-sign-detection-VietNam) — xử lý từ 10.157 ảnh gốc thành **10.043 ảnh** (19.256 khung, 82 lớp: `8.036 train` / `994 val` / `1.013 test`; 0 cặp trùng MD5 & pHash ≤ 6 chéo tập; 400 ảnh hiệu chuẩn INT8 từ `train`).
- **Huấn luyện:** Python 3.11, PyTorch, Ultralytics, Albumentations, OpenCV, `ImageHash`, `pycocotools` (NVIDIA RTX 4090).
- **Triển khai CPU & Demo:** ONNX, `onnxslim`, ONNX Runtime, **OpenVINO** (Sync & Async `THROUGHPUT`), **NNCF** (PTQ INT8), **Streamlit** (Intel Core Ultra 5 125U).

### Tải trọng số (`ckpt`) & dữ liệu đã xử lý (`data/processed`)

Tải từ [thư mục Google Drive của dự án](https://drive.google.com/drive/folders/1BHBQRR0aKZOALFQM6PHM9ZFTzByALlHJ) và giải nén trực tiếp vào **thư mục gốc dự án**:

| Gói tải về | Nội dung | Dung lượng |
|---|---|---:|
| [`ckpt.zip`](https://drive.google.com/file/d/1dcmW9o9auUS91nXCeNcioFBaJEDzohyV/view?usp=drivesdk) | Trọng số huấn luyện (`main`, `ablation`, `pretrained`) và bản xuất ONNX/OpenVINO (`exported`) cho 4 mô hình YOLO | 339 MB |
| [`data_processed.zip`](https://drive.google.com/file/d/1YYKQG-IVT4b5DSS0rW0d8rTtV2TDQpxU/view?usp=drivesdk) | 10.043 ảnh đã tiền xử lý (`train/val/test`), `classes.csv`, `data.yaml` và `calib_images.txt` | 1,20 GB |

---

## 3. Cấu trúc thư mục

```text
traffic-sign-detection/
├── configs/
│   └── train.yaml             # Cấu hình huấn luyện
├── src/
│   ├── download_data.py       # Tải dữ liệu gốc từ Hugging Face
│   ├── eda.py                 # Kiểm toán dữ liệu (MD5, pHash, mất cân bằng)
│   ├── preprocess.py          # Hợp nhất nhãn, cắt viền, gom cụm pHash, chia 3 tập
│   ├── verify_processed.py    # Xác minh 14 tiêu chí sau tiền xử lý
│   ├── scene_sensitivity.py   # Đo độ nhạy khi lọc các cụm cảnh nghi trùng
│   ├── augmentations.py       # 7 phép Albumentations + danh sách lớp nhạy hướng / đuôi dài
│   ├── train.py               # Huấn luyện 4 mô hình YOLO & đối chứng 2×2
│   ├── evaluate.py            # Đánh giá COCO 82 lớp
│   ├── export_quantize.py     # Xuất ONNX / OpenVINO FP16 / INT8 (NNCF)
│   ├── benchmark_cpu.py       # Benchmark 22 cấu hình CPU & vẽ biểu đồ Pareto
│   ├── benchmark_stream.py    # Đo thông lượng & P50/P95 chế độ Sync / Async
│   ├── benchmark_dashcam.py   # Đo hiệu năng trên video hành trình
│   ├── evaluate_dashcam.py    # Chấm độ chính xác trên mẫu khung đêm & thao trường
│   ├── error_analysis.py      # Phân rã lỗi TP/FP/CLS/LOC/BG_FP/FN & Macro-Recall
│   ├── inference_pipeline.py  # Pipeline CPU Async, hàng đợi hữu hạn & chia khung
│   └── app_streamlit.py       # Ứng dụng demo Streamlit (PyTorch FP32 vs OpenVINO INT8)
├── tests/                     # Kiểm thử tự động (unittest)
├── reports/                   # Kết quả chốt: 4 biểu đồ chính & 7 bảng số liệu tổng hợp
└── requirements.txt
```

---

## 4. Kết quả chính

### Ảnh tĩnh 82 lớp trên CPU (1.013 ảnh test, 640×640, Core Ultra 5 125U)

| Mô hình | Cấu hình | Dung lượng | Trễ TB (ms) | FPS đồng bộ | `mAP@50` | `mAP@50–95` | `AP_S` | `AR_small` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n | PyTorch FP32 | 5,30 MiB | 109,87 | 9,10 | 0,9038 | 0,7366 | 0,5857 | 0,6293 |
| YOLO11n | OpenVINO INT8 | 3,27 MiB | 48,94 | 20,43 | 0,8958 | 0,6649 | 0,4644 | 0,5168 |
| YOLO11n | OpenVINO INT8 mixed | 4,50 MiB | 87,75 | 11,40 | 0,9042 | 0,7354 | 0,5856 | 0,6254 |
| YOLO11s | OpenVINO INT8 | 9,83 MiB | 57,69 | 17,33 | 0,8886 | 0,6459 | 0,4393 | 0,5110 |
| YOLO26n | PyTorch FP32 | 5,29 MiB | 95,14 | 10,51 | 0,9141 | 0,7475 | 0,6112 | 0,6819 |
| **YOLO26n** | **OpenVINO INT8 (Mặc định)** | **3,20 MiB** | **39,30** | **25,45** | **0,9152** | **0,7356** | **0,6107** | **0,6765** |
| YOLO26s | ONNX FP32 | 36,52 MiB | 150,75 | 6,63 | 0,9123 | **0,7579** | **0,6181** | 0,6668 |
| YOLO26s | OpenVINO INT8 | 10,01 MiB | 70,02 | 14,28 | 0,9116 | 0,7458 | 0,6108 | 0,6623 |

- **Mặc định — YOLO26n OpenVINO INT8:** Giảm **66,2%** dung lượng so với ONNX FP32 (`9,48 → 3,20 MiB`), **F1 = 87,83%** (`conf=0,25`), Macro-Recall **94,15%** (16 lớp đuôi dài) và **88,70%** (20 lớp nhạy hướng).
- **DFL vs không DFL dưới INT8:** `YOLO11n/s` giảm **12,13–15,76 điểm `AP_S`** khi nén INT8 toàn phần, còn `YOLO26n` (không DFL, one-to-one) chỉ giảm **0,05 điểm `AP_S`**.
- **Đối chứng 2×2 & độ nhạy cảnh:** Lật ngang (`fliplr=0,5`) làm giảm `mAP@50–95` trên mọi cặp thử nghiệm → giữ `fliplr=0.0`. Khi lọc cụm cảnh nghi trùng (còn 506 ảnh / 65 lớp), `mAP@50` của `YOLO26n INT8` giảm từ `0,8936` xuống `0,8529`.

![Biên Pareto mAP và độ trễ CPU](reports/benchmark/pareto_frontier.png)

![Phân rã thời gian xử lý và độ chính xác sau lượng tử hóa](reports/benchmark/quantization_latency_breakdown.png)

### Luồng video trên CPU (`YOLO26n OpenVINO INT8`, Async × 4, hàng đợi `Q=1`)

| Tập video | So sánh | Trung vị FPS | Trung vị P95 (ms) |
|---|---|---:|---:|
| 4 video hành trình dài | Async × 6, `Q=16` → **Async × 4, `Q=1`** | 73,51 → **66,23** | 373,2 → **118,8** (−68,2%) |
| 6 clip camera đêm (Streamlit) | PyTorch FP32 → **OpenVINO INT8** | 6,44 → **46,17** (7,72×) | 3.785,8 → **175,0** |

![So sánh độ trễ và thông lượng trên video hành trình](reports/benchmark/dashcam_comparison.png)

---

## 5. Cài đặt & Cách sử dụng

Yêu cầu **Windows PowerShell 5.1+** và **Python 3.11**.

```powershell
# 1. Tạo môi trường & cài thư viện (CPU)
uv venv --python 3.11 .venv
uv pip install --python .\.venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt

# 2. Tải và giải nén ckpt.zip + data_processed.zip vào thư mục gốc dự án

# 3. Chạy ứng dụng demo Streamlit (http://127.0.0.1:8501)
.\.venv\Scripts\streamlit.exe run src\app_streamlit.py --server.headless true --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false --server.maxUploadSize 512
```

### Lệnh CLI & kiểm thử

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -B -m unittest discover -s tests -v                                             # Chạy unit test
& $py -B src\train.py --config configs\train.yaml --model yolo26n --dry-run          # Kiểm tra cấu hình train
& $py -B src\export_quantize.py                                                      # Xuất & lượng tử hóa INT8
& $py -B src\benchmark_cpu.py                                                        # Đo 22 cấu hình CPU
```

---

## 6. Giới hạn & Hướng phát triển

- Độ trễ trung bình đơn khung ở chế độ Async vẫn vượt 33,3 ms do thời gian chờ hàng đợi.
- Trên video hành trình thực tế có nhiều biển báo nhỏ/xa, mô hình 640×640 còn bỏ sót nhiều chuỗi (`7/14` đêm, `8/34` thao trường). Nhánh `v2` tiếp tục thử nghiệm cải tiến kiến trúc/hàm mất mát cho biển nhỏ, nâng độ phân giải video kèm bộ xác minh và bổ sung dữ liệu chuyến đi mới tại Việt Nam.

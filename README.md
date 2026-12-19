# KolektorSDD2 — Product Condition & Defect AI Scanner Engine

> **Microservice AI Độc Lập**: Hệ thống thị giác máy tính quét bề mặt sản phẩm, tự động bóc tách phông nền, phát hiện khuyết tật (xước, cấn, móp) và đánh giá độ mới theo cấp bậc Grade (S, A, B, C).

---

## 1. Tổng quan Dự án

`KolektorSDD2` được thiết kế như một **AI Inference Microservice** hiệu năng cao, phục vụ cho việc giám định chất lượng ngoại quan của thiết bị công nghệ và linh kiện đã qua sử dụng.

### Các công nghệ và tính năng cốt lõi:
1. **Phát hiện khuyết tật (YOLOv8 + ONNX Runtime)**:
   - Ưu tiên chạy mô hình qua **ONNX Runtime (CPU Optimized)** với độ trễ siêu thấp (`< 150ms / ảnh`).
   - Tự động xuất từ `weights.pt` sang `weights.onnx` ở lần khởi động đầu tiên.
2. **Tự động bóc tách phông nền (RemBG U2Net)**:
   - Loại bỏ hoàn toàn mặt bàn, vân gỗ, bóng đổ hoặc các vật thể gây nhiễu xung quanh sản phẩm.
   - Hỗ trợ 2 chế độ: `fast` (`u2netp` tốc độ cao cho Webcam) và `quality` (`u2net` chi tiết cao cho ảnh tĩnh).
3. **Bộ lọc quang học thông minh (Optical Quality Filter)**:
   - Kiểm tra độ sắc nét (**Laplacian Variance**) để cảnh báo ảnh bị nhòe rung tay.
   - Nhận diện và giảm thiểu ảnh hưởng của vùng lóa sáng phản chiếu (**Specular Glare Suppression**).
4. **Giao diện Web tương tác tích hợp sẵn**:
   - Tích hợp sẵn UI tại trang chủ `http://localhost:8000`, hỗ trợ cả quét trực tiếp qua Webcam lẫn tải ảnh lên.

---

## 2. Cấu trúc Thư mục

```
E:\KolektorSDD2/
├── main.py                 # FastAPI Application & Giao diện Web HTML tích hợp (Cổng 8000)
├── pipeline.py             # Pipeline AI lõi: Quản lý YOLO, ONNX, RemBG & Condition Grading
├── weights.pt              # Trọng số mô hình YOLO PyTorch gốc
├── weights.onnx            # Trọng số mô hình đã tối ưu hóa cho ONNX Runtime CPU
├── requirements.txt        # Danh sách các thư viện phụ thuộc
├── Note                    # Ghi chú lệnh chạy nhanh (python main.py)
├── train_seg.py            # Script huấn luyện mô hình phân đoạn (Segmentation)
├── prepare_seg_dataset.py  # Chuẩn bị dữ liệu phân chia tập train/val
├── convers_dataset.py      # Chuyển đổi nhãn Kolektor sang định dạng YOLO
└── train_label/            # Nhãn chú thích dữ liệu mẫu
```

---

## 3. Cài đặt Môi trường (Setup)

### Bước 1: Chuẩn bị Python
Yêu cầu Python phiên bản `3.10` đến `3.13`. Khuyên dùng chung môi trường ảo `.venv` của dự án lớn hoặc tạo môi trường riêng:

```bash
# Di chuyển vào thư mục
cd E:\KolektorSDD2

# Cài đặt các thư viện cần thiết
pip install -r requirements.txt
```

> **Lưu ý ở lần chạy đầu tiên**: Thư viện `rembg` sẽ tự động tải trọng số tách nền `u2netp` (~4MB) và `u2net` (~170MB) về máy. Hãy đảm bảo máy tính có kết nối mạng ở lần chạy đầu.

---

## 4. Hướng dẫn Khởi chạy Dịch vụ

### Khởi động Server AI:
```bash
python main.py
```
- Dịch vụ sẽ tự động nạp mô hình, pre-warm engine và lắng nghe tại:
  **`http://localhost:8000`**

### Kiểm tra Trạng thái (Health Check):
Mở trình duyệt hoặc dùng curl truy cập:
```bash
curl http://localhost:8000/health
```
Phản hồi mẫu:
```json
{
  "status": "healthy",
  "service": "Product Condition & Defect AI Scanner",
  "engine": "ONNX Runtime (CPU Optimized)",
  "models": {
    "defect_detector": "ONNX Runtime (CPU Optimized) (weights.pt)",
    "bg_remover_fast": "u2netp",
    "bg_remover_quality": "u2net"
  }
}
```

### Trải nghiệm Giao diện Quét Trực tiếp (Web UI):
Mở trình duyệt truy cập thẳng vào **`http://localhost:8000`**:
- Bạn có thể **bật Webcam** để soi trực tiếp sản phẩm, hoặc kéo thả một bức ảnh có sẵn.
- Bấm **"Quét AI & Thẩm Định"**: Hệ thống sẽ hiển thị ảnh đã bóc tách nền, khoanh viền đỏ quanh vết trầy xước, hiển thị tỷ lệ hư tổn và xếp hạng Grade (S, A, B, C) kèm điểm số `% condition`.

---

## 5. Ghép Nối với Hệ thống UniMart CV (Backend Node.js)

Để hệ thống chính (`Computer Vision`) sử dụng dịch vụ của `KolektorSDD2` thay cho dịch vụ mặc định, bạn chỉ cần thực hiện 1 bước duy nhất:

Mở file **`E:\Computer Vision\backend\.env`** và cấu hình dòng sau:
```env
YOLO_PREDICT_URL=http://127.0.0.1:8000/predict
```

Lúc này, khi người dùng chụp 6 ảnh trên hệ thống UniMart, Backend Node.js sẽ tự động chuyển tiếp ảnh sang endpoint `http://127.0.0.1:8000/predict` của KolektorSDD2 để nhận diện khuyết tật!

---

## 6. Đặc tả API Dành cho Developer Tích hợp (API Spec)

Nếu bạn muốn tích hợp `KolektorSDD2` vào bất kỳ dự án nào khác, hãy sử dụng endpoint sau:

### Endpoint: Quét Khuyết Tật & Đánh Giá Độ Mới
- **URL**: `http://localhost:8000/predict`
- **Method**: `POST`
- **Content-Type**: `multipart/form-data`

### Tham số Gửi lên (Request Body):
| Tham số | Kiểu dữ liệu | Mặc định | Ý nghĩa |
| :--- | :--- | :--- | :--- |
| `file` | File (Ảnh) | **Bắt buộc** | File ảnh định dạng JPG, PNG hoặc WEBP |
| `mode` | String | `"fast"` | Chế độ tách nền: `"fast"` (nhanh cho camera) hoặc `"quality"` (chính xác cao) |
| `conf_threshold`| Float | `0.25` | Ngưỡng tin cậy của YOLO (từ `0.10` đến `0.90`) |
| `remove_bg` | Boolean | `true` | Bật (`true`) hoặc tắt (`false`) chế độ tự động xóa phông nền |

### Cấu trúc JSON Kết quả Trả về (Response):
```json
{
  "status": "success",
  "is_product_detected": true,
  "product_info": {
    "bbox": [190, 211, 1263, 955],
    "surface_area_pixels": 452100,
    "surface_coverage_percent": 68.5
  },
  "defect_count": 1,
  "defects": [
    {
      "class_id": 0,
      "class_name": "scratch",
      "confidence": 0.86,
      "bbox": [450, 320, 520, 390],
      "area_pixels": 420,
      "overlap_with_product": 100.0
    }
  ],
  "condition_evaluation": {
    "grade": "A",
    "label": "Rất tốt (Like-New)",
    "condition_score": 92,
    "damage_percentage": 0.09,
    "summary": "Bề mặt sản phẩm gần như hoàn hảo, phát hiện 1 vết xước rất nhỏ chiếm 0.09% diện tích."
  },
  "visualizations": {
    "result_image": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQ..."
  },
  "timings_ms": {
    "bg_removal": 85,
    "yolo_inference": 42,
    "total": 138
  }
}
```

---

## 7. Huấn Luyện Lại Mô Hình (Advanced Training)

Nếu bạn có tập dữ liệu bề mặt khuyết tật mới và muốn huấn luyện lại:
1. **Chuẩn bị & chuyển đổi nhãn**:
   ```bash
   python convers_dataset.py
   ```
2. **Chia tập dữ liệu Train / Validation**:
   ```bash
   python prepare_seg_dataset.py
   ```
3. **Thực thi Huấn luyện**:
   ```bash
   python train_seg.py
   ```
   Sau khi train xong, sao chép file `best.pt` mới vào thư mục gốc và đổi tên thành `weights.pt`. Server sẽ tự động cập nhật sang file `weights.onnx` mới ở lần chạy tiếp theo.

---

## 8. Xử lý Sự cố (Troubleshooting)

- **Cổng 8000 bị chiếm dụng (`Address already in use`)**:
  - Tắt tiến trình đang giữ cổng 8000:
    ```powershell
    Get-Process -Id (Get-NetTCPConnection -LocalPort 8000).OwningProcess | Stop-Process -Force
    ```
- **Chưa có file `weights.onnx`**:
  - Không cần lo lắng. `pipeline.py` sẽ tự động chuyển đổi từ `weights.pt` sang `weights.onnx` ở lần chạy đầu tiên. Nếu máy thiếu thư viện ONNX, hệ thống sẽ tự động fallback về chạy PyTorch CPU bình thường.

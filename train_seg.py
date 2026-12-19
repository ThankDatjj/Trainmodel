"""
Kịch bản huấn luyện mô hình YOLO11-Seg (Instance Segmentation)
chuyên biệt cho bài toán phát hiện vết xước bề mặt sản phẩm.
"""
import os
import sys
from ultralytics import YOLO


def train_scratch_segmentation(
    data_yaml: str = "dataset_seg/dataset_seg.yaml",
    base_model: str = "yolo11n-seg.pt",
    epochs: int = 60,
    imgsz: int = 640,
    batch: int = 16,
    project: str = "runs/scratch_seg",
    name: str = "train_v1"
):
    print("=" * 65)
    print(" BẮT ĐẦU HUẤN LUYỆN MÔ HÌNH PHÂN ĐOẠN VẾT XƯỚC (YOLO11-SEG)")
    print(f" - Model khởi điểm: {base_model}")
    print(f" - File cấu hình dữ liệu: {data_yaml}")
    print(f" - Kích thước ảnh: {imgsz}x{imgsz}")
    print(f" - Epochs: {epochs} | Batch: {batch}")
    print("=" * 65)

    if not os.path.exists(data_yaml):
        print(f"[Lỗi] Không tìm thấy file {data_yaml}. Vui lòng chạy 'python prepare_seg_dataset.py' trước.")
        sys.exit(1)

    # Khởi tạo mô hình Segmentation
    model = YOLO(base_model)

    # Huấn luyện với siêu tham số tối ưu cho vết xước mảnh
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=project,
        name=name,
        task="segment",
        exist_ok=True,
        # Tối ưu hóa cho khuyết tật nhỏ:
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        mosaic=0.5,        # Giảm mosaic ở các epoch cuối để tránh méo mó vết xước
        close_mosaic=10,
        fliplr=0.5,
        flipud=0.5,
        degrees=10.0,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        save=True,
        val=True,
        verbose=True
    )

    print("=" * 65)
    print(" HUẤN LUYỆN HOÀN TẤT!")
    print(f" Trọng số tốt nhất được lưu tại: {project}/{name}/weights/best.pt")
    print(" Bạn có thể đổi tên best.pt thành weights.pt để thay thế mô hình hiện tại.")
    print("=" * 65)
    return results


if __name__ == "__main__":
    train_scratch_segmentation()

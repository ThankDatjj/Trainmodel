import os
import glob
import cv2
import numpy as np
import shutil
from pathlib import Path


def mask_to_normalized_polygons(mask: np.ndarray, min_area: int = 15, epsilon_factor: float = 0.003):
    """
    Chuyển đổi ảnh Ground Truth mask trắng đen sang danh sách polygon chuẩn hóa (0.0 - 1.0) cho YOLO-Seg.
    """
    h, w = mask.shape[:2]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_KCOS)
    
    polygons = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        
        # Làm mịn đa giác với Ramer-Douglas-Peucker algorithm
        epsilon = epsilon_factor * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        
        # YOLO-seg yêu cầu ít nhất 3 điểm (6 tọa độ)
        if len(approx) < 3:
            continue
            
        pts = approx.reshape(-1, 2)
        norm_coords = []
        for x, y in pts:
            norm_x = min(1.0, max(0.0, float(x) / w))
            norm_y = min(1.0, max(0.0, float(y) / h))
            norm_coords.extend([round(norm_x, 6), round(norm_y, 6)])
            
        polygons.append(norm_coords)
        
    return polygons


def build_yolo_seg_dataset(
    output_dir: str = "dataset_seg",
    train_split_ratio: float = 0.8,
    include_negative_samples: bool = True,
    max_negatives_ratio: float = 1.0  # Tỉ lệ mẫu âm bản (ảnh sạch) cân bằng với mẫu có lỗi
):
    """
    Tự động xây dựng tập dữ liệu YOLO Instance Segmentation chuẩn công nghiệp:
    1. Đọc toàn bộ ảnh gốc và ảnh mask (_GT.png) từ train/ và test/.
    2. Chuyển đổi vết xước thành tọa độ Polygon.
    3. Tạo các file nhãn rỗng cho ảnh sạch (Negative Samples) để triệt tiêu lỗi nhận diện nhầm.
    4. Phân chia Train/Val và tạo file dataset_seg.yaml.
    """
    print("=" * 65)
    print(" BẮT ĐẦU TẠO BỘ DỮ LIỆU YOLO INSTANCE SEGMENTATION (YOLO-SEG)")
    print("=" * 65)
    
    out_path = Path(output_dir)
    img_train_dir = out_path / "images" / "train"
    img_val_dir = out_path / "images" / "val"
    lbl_train_dir = out_path / "labels" / "train"
    lbl_val_dir = out_path / "labels" / "val"
    
    for d in [img_train_dir, img_val_dir, lbl_train_dir, lbl_val_dir]:
        d.mkdir(parents=True, exist_ok=True)
        
    # Gom toàn bộ ảnh từ các thư mục train và test hiện có
    all_raw_images = []
    for folder in ["train", "test"]:
        if os.path.exists(folder):
            pngs = glob.glob(os.path.join(folder, "*.png"))
            # Bỏ qua các file ground truth _GT
            origs = [p for p in pngs if not p.endswith("_GT.png")]
            all_raw_images.extend(origs)
            
    print(f"[Dataset] Tìm thấy tổng cộng {len(all_raw_images)} ảnh gốc.")
    
    positive_samples = []
    negative_samples = []
    
    for img_path in all_raw_images:
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        parent = os.path.dirname(img_path)
        
        # Tìm file GT tương ứng (có thể nằm cùng thư mục hoặc trong train_GT / test_GT)
        gt_candidates = [
            os.path.join(parent, f"{base_name}_GT.png"),
            os.path.join(f"{parent}_GT", f"{base_name}_GT.png"),
            os.path.join(f"{parent}_GT", f"{base_name}.png")
        ]
        
        gt_file = None
        for cand in gt_candidates:
            if os.path.exists(cand):
                gt_file = cand
                break
                
        has_defect = False
        polygons = []
        
        if gt_file:
            gt_mask = cv2.imread(gt_file, cv2.IMREAD_GRAYSCALE)
            if gt_mask is not None and np.count_nonzero(gt_mask) > 15:
                polygons = mask_to_normalized_polygons(gt_mask)
                if polygons:
                    has_defect = True
                    
        if has_defect:
            positive_samples.append((img_path, polygons))
        else:
            negative_samples.append(img_path)
            
    print(f"[Dataset] Mẫu có vết xước (Positives): {len(positive_samples)}")
    print(f"[Dataset] Mẫu sạch hoàn toàn (Negatives): {len(negative_samples)}")
    
    # Giới hạn số lượng mẫu âm bản theo tỉ lệ cân bằng
    if include_negative_samples:
        max_negs = int(len(positive_samples) * max_negatives_ratio)
        np.random.seed(42)
        selected_negatives = list(np.random.choice(negative_samples, min(len(negative_samples), max_negs), replace=False))
    else:
        selected_negatives = []
        
    print(f"[Dataset] Lựa chọn {len(selected_negatives)} mẫu sạch làm Negative Samples để triệt tiêu lỗi nhận nhầm.")
    
    # Kết hợp và chia Train/Val ngẫu nhiên
    all_data = []
    for img_p, polys in positive_samples:
        all_data.append((img_p, polys, True))
    for img_p in selected_negatives:
        all_data.append((img_p, [], False))
        
    np.random.shuffle(all_data)
    
    split_idx = int(len(all_data) * train_split_ratio)
    train_set = all_data[:split_idx]
    val_set = all_data[split_idx:]
    
    print(f"[Dataset] Tập Train: {len(train_set)} ảnh | Tập Val: {len(val_set)} ảnh")
    
    def export_split(dataset, img_target_dir, lbl_target_dir):
        for img_p, polys, is_pos in dataset:
            bname = os.path.basename(img_p)
            dest_img = img_target_dir / bname
            shutil.copy2(img_p, dest_img)
            
            txt_name = os.path.splitext(bname)[0] + ".txt"
            dest_txt = lbl_target_dir / txt_name
            
            with open(dest_txt, "w") as f:
                if is_pos and polys:
                    for poly in polys:
                        coords_str = " ".join([str(c) for c in poly])
                        # Class 0: scratch/defect
                        f.write(f"0 {coords_str}\n")
                else:
                    # File nhãn rỗng dành cho Negative Sample
                    pass
                    
    print("[Dataset] Đang sao chép và tạo file nhãn Polygon...")
    export_split(train_set, img_train_dir, lbl_train_dir)
    export_split(val_set, img_val_dir, lbl_val_dir)
    
    # Tạo file cấu hình dataset_seg.yaml
    yaml_content = f"""# Cấu hình tập dữ liệu YOLO11-Seg kiểm tra vết xước bề mặt sản phẩm
path: {out_path.resolve().as_posix()}
train: images/train
val: images/val

names:
  0: scratch_defect
"""
    yaml_file = out_path / "dataset_seg.yaml"
    with open(yaml_file, "w") as f:
        f.write(yaml_content)
        
    print("=" * 65)
    print(f" HOÀN TẤT TẠO DATASET TẠI: {out_path.resolve()}")
    print(f" File cấu hình: {yaml_file.resolve()}")
    print("=" * 65)
    return str(yaml_file)


if __name__ == "__main__":
    build_yolo_seg_dataset()

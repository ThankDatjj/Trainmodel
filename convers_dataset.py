import cv2
import os
import glob

# Đường dẫn đến thư mục chứa ảnh của KSDD2 (ví dụ thư mục train)
folder_path = "./test"

# Tìm tất cả các file Ground Truth (Label)
gt_files = glob.glob(os.path.join(folder_path, "*_GT.png"))

for gt_file in gt_files:
    # Đọc ảnh mask bằng OpenCV ở chế độ trắng đen
    mask = cv2.imread(gt_file, cv2.IMREAD_GRAYSCALE)
    img_height, img_width = mask.shape
    
    # Tìm các đường viền (contours) của vùng màu trắng (vết xước)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Tạo file txt cùng tên với ảnh gốc (bỏ chữ _GT)
    txt_filename = gt_file.replace("_GT.png", ".txt")
    
    with open(txt_filename, "w") as f:
        for contour in contours:
            # Bỏ qua các nhiễu quá nhỏ (chỉ lấy vết xước đủ lớn)
            if cv2.contourArea(contour) < 10: 
                continue
                
            # Lấy khung chữ nhật bao quanh vết xước
            x, y, w, h = cv2.boundingRect(contour)
            
            # Chuyển đổi sang định dạng YOLO (Tọa độ tâm và normalize về khoảng 0-1)
            x_center = (x + w / 2) / img_width
            y_center = (y + h / 2) / img_height
            width = w / img_width
            height = h / img_height
            
            # class_id = 0 (Giả sử 0 là 'defect' / 'lỗi')
            class_id = 0
            
            # Ghi vào file txt
            f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
            
    print(f"Đã tạo file YOLO label: {txt_filename}")
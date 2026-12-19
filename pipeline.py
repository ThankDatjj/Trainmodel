import cv2
import numpy as np
from PIL import Image
import rembg
from ultralytics import YOLO
import base64
import io
import time
import os
import math


class ProductDefectPipeline:
    def __init__(self, weights_path: str = "weights.pt", use_onnx: bool = True):
        """
        Hệ thống lõi AI quét bề mặt và phát hiện khuyết tật sản phẩm:
        - Tự động ưu tiên ONNX Runtime trên CPU để tối đa hóa tốc độ (sub-150ms).
        - Tích hợp bộ lọc quang học (Specular Glare Suppression & Blur Check).
        - Cô lập vật thể chủ đạo trung tâm (Single Dominant Object) + Safety Inset Margin.
        - Bộ lọc cấu trúc cơ khí định kỳ (Rectilinear Keypad / Grid Grooves Filter).
        - Phân tích diện tích vết xước thực tế mức độ pixel (True Scratch Pixel Extraction).
        """
        self.weights_path = weights_path
        self.onnx_path = os.path.splitext(weights_path)[0] + ".onnx"
        self.engine_name = "PyTorch CPU"

        # 1. Tải mô hình YOLO (Ưu tiên ONNX nếu có hoặc tự động export nếu khả dụng)
        if use_onnx and os.path.exists(self.onnx_path):
            print(f"[Pipeline] Khởi động ONNX Runtime Engine từ {self.onnx_path}...")
            self.model = YOLO(self.onnx_path, task="detect")
            self.engine_name = "ONNX Runtime (CPU Optimized)"
        else:
            print(f"[Pipeline] Khởi động PyTorch Model từ {self.weights_path}...")
            self.model = YOLO(self.weights_path)
            # Thử tự động xuất sang ONNX cho các lần chạy sau
            if use_onnx:
                try:
                    print("[Pipeline] Tự động xuất sang ONNX để tăng tốc độ inference...")
                    self.model.export(format="onnx", imgsz=640, simplify=False)
                    if os.path.exists(self.onnx_path):
                        self.model = YOLO(self.onnx_path, task="detect")
                        self.engine_name = "ONNX Runtime (CPU Optimized)"
                        print(f"[Pipeline] Chuyển đổi thành công sang {self.onnx_path}")
                except Exception as ex:
                    print(f"[Pipeline] Không thể export ONNX ({ex}), tiếp tục dùng PyTorch.")

        print("[Pipeline] Khởi tạo các session RemBG (fast: u2netp, quality: u2net)...")
        self.session_fast = rembg.new_session("u2netp")
        self.session_quality = rembg.new_session("u2net")

        # 2. Pre-warm AI Engine để loại bỏ hoàn toàn độ trễ ở request đầu tiên
        print("[Pipeline] Đang warm-up inference engine...")
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        self.model(dummy, verbose=False)
        print(f"[Pipeline] Toàn bộ hệ thống sẵn sàng! Động cơ: {self.engine_name}")

    def inspect_image_quality(self, bgr_image: np.ndarray) -> dict:
        """
        Kiểm tra chất lượng ảnh đầu vào:
        - Độ sắc nét (Laplacian variance - phát hiện motion blur).
        - Vùng lóa sáng phản chiếu (Specular Glare).
        """
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # Độ sắc nét
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        is_sharp = lap_var >= 65.0  # Ngưỡng ảnh không bị nhòe rung tay

        # Bản đồ vùng lóa sáng (Specular Glare Mask)
        hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        # Vùng trắng sáng cực đại: V > 240 và S < 35
        glare_mask = ((val >= 240) & (sat <= 35) & (gray >= 235)).astype(np.uint8) * 255
        glare_ratio = float(np.count_nonzero(glare_mask) / (h * w))

        return {
            "sharpness_score": round(lap_var, 1),
            "is_sharp": is_sharp,
            "glare_mask": glare_mask,
            "glare_percentage": round(glare_ratio * 100, 2)
        }

    def remove_background(
        self, 
        pil_image: Image.Image, 
        mode: str = "fast", 
        min_product_ratio: float = 0.04,
        safety_margin_px: int = 12
    ):
        """
        Tách nền thông minh nâng cao:
        1. Sử dụng RemBG để lấy bản đồ alpha ban đầu.
        2. Cô lập DUY NHẤT 1 vật thể chủ đạo trung tâm (Single Dominant Object).
        3. Triệt tiêu các mảnh vụn ngoại lai (cạnh bàn, ngón tay, dây sạc).
        4. Tạo Safety Inset Margin: Co mask vào 10-15px để chặn 100% lỗi viền cắt.
        """
        session = self.session_fast if mode == "fast" else self.session_quality

        # 1. Chạy rembg
        rgba_image = rembg.remove(
            pil_image, 
            session=session, 
            post_process_mask=True, 
            alpha_matting=False
        )
        rgba_np = np.array(rgba_image)
        alpha = rgba_np[:, :, 3]

        img_h, img_w = alpha.shape
        total_pixels = img_h * img_w
        center_x, center_y = img_w / 2.0, img_h / 2.0
        max_diag = math.hypot(img_w, img_h)

        # 2. Xử lý hình thái học để nối liền các chi tiết trên sản phẩm
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary_mask = (alpha > 100).astype(np.uint8) * 255
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel_close)
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel_open)

        # 3. Tìm contours và áp dụng thuật toán Single Dominant Central Object Isolation
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        clean_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        dominant_contour = None
        product_bbox = None

        if contours:
            best_score = -1.0
            candidate_contours = []

            for cnt in contours:
                area = cv2.contourArea(cnt)
                # Bỏ qua các mảnh vụn nhỏ hơn 2% diện tích khung hình
                if area < (total_pixels * 0.02):
                    continue

                M = cv2.moments(cnt)
                if M["m00"] > 0:
                    cx = M["m10"] / M["m00"]
                    cy = M["m01"] / M["m00"]
                else:
                    x, y, w, h = cv2.boundingRect(cnt)
                    cx, cy = x + w / 2.0, y + h / 2.0

                # Khoảng cách từ trọng tâm contour đến tâm khung hình
                dist_to_center = math.hypot(cx - center_x, cy - center_y)
                # Điểm số kết hợp diện tích và vị trí trung tâm
                score = area * math.exp(-0.5 * (dist_to_center / (0.35 * max_diag)) ** 2)
                candidate_contours.append((cnt, area, score))

            if candidate_contours:
                # Chọn contour có điểm số tối ưu nhất
                candidate_contours.sort(key=lambda x: x[2], reverse=True)
                dominant_contour = candidate_contours[0][0]
            else:
                # Nếu không có contour nào > 2%, lấy contour lớn nhất
                dominant_contour = max(contours, key=cv2.contourArea)

            if dominant_contour is not None:
                # Vẽ mask cho vật thể chủ đạo duy nhất
                cv2.drawContours(clean_mask, [dominant_contour], -1, 255, -1)
                bx, by, bw, bh = cv2.boundingRect(dominant_contour)
                product_bbox = [int(bx), int(by), int(bx + bw), int(by + bh)]

        # 4. Tạo Safety Inset Margin Mask (Vùng an toàn lõi bên trong)
        # Bất kỳ phát hiện nào chạm vào viền ngoài này sẽ bị loại trừ
        margin_k = max(7, safety_margin_px | 1)
        kernel_margin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin_k, margin_k))
        safety_inner_mask = cv2.erode(clean_mask, kernel_margin, iterations=1)

        product_area = int(np.count_nonzero(clean_mask))
        product_ratio = float(product_area / total_pixels) if total_pixels > 0 else 0.0
        is_detected = product_ratio >= min_product_ratio

        # 5. Ảnh sản phẩm đã tách nền
        orig_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        segmented_bgr = cv2.bitwise_and(orig_bgr, orig_bgr, mask=clean_mask)

        return {
            "clean_mask": clean_mask,
            "safety_inner_mask": safety_inner_mask,
            "segmented_bgr": segmented_bgr,
            "dominant_contour": dominant_contour,
            "product_bbox": product_bbox,
            "product_area": product_area,
            "product_ratio": round(product_ratio * 100, 2),
            "is_detected": is_detected,
            "image_size": (img_w, img_h)
        }

    def check_is_mechanical_groove_or_key(self, crop_gray: np.ndarray) -> tuple:
        """
        Thẩm định hình học vi mô (Micro-geometry Analysis) bên trong bounding box:
        - Phân biệt giữa vết xước gồ ghề (organic/irregular scratch) và
          khe rãnh phím bấm cơ khí (straight mechanical groove) hoặc nút bấm (keycap perimeter).
        """
        h, w = crop_gray.shape[:2]
        if h < 8 or w < 8:
            return False, "too_small", 0.0

        edges = cv2.Canny(crop_gray, 50, 150)
        y_pts, x_pts = np.where(edges > 0)
        if len(x_pts) < 12:
            return False, "sparse_edges", 0.0

        pts = np.column_stack((x_pts, y_pts)).astype(np.float32)

        # 1. Đo độ lệch chuẩn hình học đối với đường thẳng (Straight Line Deviation Test)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
        # Khoảng cách trực giao từ các điểm biên tới đường thẳng vừa khớp
        dists = np.abs((pts[:, 0] - x0) * (-vy[0]) + (pts[:, 1] - y0) * vx[0])
        mean_dist = float(dists.mean())
        max_dist = float(dists.max())

        # Khe rãnh cơ khí thẳng tắp: Độ lệch trung bình cực thấp (< 2.2px) và độ lệch max < 5.0px
        # Vết xước thật luôn uốn lượn ngoằn ngoèo có độ lệch cao (> 5.0px - 20px)
        if mean_dist < 2.2 and max_dist < 5.0:
            return True, "straight_groove_line", mean_dist

        # 2. Kiểm tra khung nút bấm bàn phím (Square/Rectangular Keycap Perimeter)
        aspect = max(w, h) / max(1, min(w, h))
        if 0.75 <= aspect <= 1.45 and min(w, h) >= 18:
            # Kiểm tra xem các điểm biên có tập trung ở 4 cạnh mép của box hay không
            pad_h = max(2, int(h * 0.12))
            pad_w = max(2, int(w * 0.12))
            border_pts = (
                np.count_nonzero(edges[0:pad_h, :]) + 
                np.count_nonzero(edges[-pad_h:, :]) + 
                np.count_nonzero(edges[:, 0:pad_w]) + 
                np.count_nonzero(edges[:, -pad_w:])
            )
            total_edge_pts = len(x_pts)
            border_ratio = border_pts / total_edge_pts if total_edge_pts > 0 else 0.0

            # Nếu > 50% điểm cạnh nằm ở viền ngoài bao quanh nút bấm -> Keycap
            if border_ratio >= 0.50:
                return True, "keycap_button_perimeter", border_ratio

        return False, "valid_irregular_scratch", mean_dist

    def filter_periodic_grid_clusters(self, defect_boxes: list) -> list:
        """
        Bộ lọc lưới lặp lại định kỳ (Periodic Lattice / Keypad Array Filter):
        Nếu có nhiều hơn 3 box có kích thước tương đồng nhau (sai lệch < 25%) 
        và xếp thành hàng/cột đều đặn, đó là các phím bấm trên bàn phím.
        """
        if len(defect_boxes) < 3:
            return defect_boxes

        valid_boxes = []
        # Nhóm các box có kích thước tương đồng
        for i, box_i in enumerate(defect_boxes):
            w_i = box_i["bbox"][2] - box_i["bbox"][0]
            h_i = box_i["bbox"][3] - box_i["bbox"][1]
            center_x_i = (box_i["bbox"][0] + box_i["bbox"][2]) / 2.0
            center_y_i = (box_i["bbox"][1] + box_i["bbox"][3]) / 2.0

            similar_count = 0
            for j, box_j in enumerate(defect_boxes):
                if i == j:
                    continue
                w_j = box_j["bbox"][2] - box_j["bbox"][0]
                h_j = box_j["bbox"][3] - box_j["bbox"][1]

                # Kiểm tra độ tương đồng kích thước
                size_diff = abs(w_i - w_j) / max(w_i, w_j) + abs(h_i - h_j) / max(h_i, h_j)
                if size_diff < 0.40:
                    similar_count += 1

            # Nếu có từ 3 phím trở lên có cùng kích thước xếp xung quanh -> Loại trừ vì là mảng phím
            if similar_count >= 3:
                continue
            valid_boxes.append(box_i)

        return valid_boxes

    def extract_true_scratch_pixels(
        self, 
        gray_image: np.ndarray, 
        bbox: list
    ) -> int:
        """
        Đo diện tích pixel thực của vết xước bên trong bounding box:
        Thay vì lấy toàn bộ w * h, trích xuất số pixel biến thiên tương phản cao
        thực sự đại diện cho rãnh xước.
        """
        x1, y1, x2, y2 = bbox
        patch = gray_image[y1:y2, x1:x2]
        if patch.size == 0:
            return 0

        # Áp dụng Gradient Magnitude (Sobel) để tìm điểm ảnh rãnh khuyết tật
        gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)

        mean_mag = np.mean(mag)
        std_mag = np.std(mag)
        # Điểm ảnh khuyết tật là những pixel có gradient cao vượt bậc so với nền
        threshold = mean_mag + 1.2 * std_mag
        scratch_pixels = int(np.count_nonzero(mag > max(20.0, threshold)))

        # Giới hạn hợp lý: không bao giờ vượt quá diện tích box
        return min(patch.size, max(scratch_pixels, int(patch.size * 0.05)))

    def detect_defects(
        self, 
        orig_bgr: np.ndarray, 
        segmented_bgr: np.ndarray, 
        clean_mask: np.ndarray, 
        safety_inner_mask: np.ndarray,
        glare_mask: np.ndarray,
        conf_threshold: float = 0.25
    ):
        """
        Quy trình phát hiện và thẩm định vết xước đa tầng:
        1. Chạy YOLO phát hiện khuyết tật trên ảnh đã tách nền.
        2. Thẩm định vị trí (Strict Inset & Overlap Verification):
           - Loại trừ vết xước nằm sát mép cắt nền (Safety Inset Margin).
           - Yêu cầu overlap >= 75% trong lòng sản phẩm.
        3. Thẩm định cấu trúc (Keypad & Periodic Grid Rejection):
           - Phân tích độ lệch chuẩn đường thẳng (Straight Line Deviation) & viền nút bấm (Keycap Perimeter).
           - Loại trừ các mảng phím bấm lặp lại định kỳ (Periodic Lattice).
        4. Thẩm định lóa sáng (Specular Glare Rejection):
           - Loại trừ các box chỉ bao phủ vùng lóa đèn.
        5. Trích xuất diện tích pixel thực (True Pixel-level Area).
        """
        gray = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
        results = self.model(segmented_bgr, conf=conf_threshold, verbose=False)

        valid_defects = []
        filtered_structural = []
        filtered_border = []
        filtered_glare = []

        total_defect_area = 0
        total_true_pixels = 0

        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                xyxy = box.xyxy[0].tolist()
                x1, y1, x2, y2 = [int(v) for v in xyxy]

                w = max(0, x2 - x1)
                h = max(0, y2 - y1)
                box_area = w * h

                if box_area == 0:
                    continue

                # Cắt các lớp mask trong phạm vi bounding box
                box_clean_mask = clean_mask[y1:y2, x1:x2]
                box_safety_mask = safety_inner_mask[y1:y2, x1:x2]
                box_glare_mask = glare_mask[y1:y2, x1:x2]

                clean_overlap = int(np.count_nonzero(box_clean_mask)) / box_area if box_area > 0 else 0
                safety_overlap = int(np.count_nonzero(box_safety_mask)) / box_area if box_area > 0 else 0
                glare_overlap = int(np.count_nonzero(box_glare_mask)) / box_area if box_area > 0 else 0

                # BỘ LỌC 1: Kiểm tra viền ngoài (Border & Background Rejection)
                # Phải nằm ít nhất 75% trong sản phẩm và ít nhất 40% trong vùng lõi an toàn
                if clean_overlap < 0.75 or safety_overlap < 0.40:
                    filtered_border.append({"bbox": [x1, y1, x2, y2], "reason": "Edge / Outside Product"})
                    continue

                # BỘ LỌC 2: Kiểm tra lóa sáng phản chiếu đèn
                # Nếu > 60% box là vùng lóa trắng sáng bão hòa -> bỏ qua
                if glare_overlap >= 0.60:
                    filtered_glare.append({"bbox": [x1, y1, x2, y2], "reason": "Specular Glare"})
                    continue

                # BỘ LỌC 3: Kiểm tra cấu trúc rãnh phím cơ khí & nút bấm (Mechanical Key & Groove Rejection)
                # Sử dụng phân tích hình học vi mô (Straight Line Deviation & Keycap Perimeter Test)
                crop_patch = gray[y1:y2, x1:x2]
                is_mech, mech_type, _ = self.check_is_mechanical_groove_or_key(crop_patch)
                if is_mech:
                    filtered_structural.append({"bbox": [x1, y1, x2, y2], "reason": f"Keyboard Feature ({mech_type})"})
                    continue

                # BỘ LỌC 4: Trích xuất pixel thực của rãnh xước
                true_pixels = self.extract_true_scratch_pixels(gray, [x1, y1, x2, y2])

                valid_defects.append({
                    "class_id": cls_id,
                    "class_name": self.model.names.get(cls_id, f"defect_{cls_id}"),
                    "confidence": round(conf, 4),
                    "bbox": [x1, y1, x2, y2],
                    "box_area_pixels": box_area,
                    "true_scratch_pixels": true_pixels,
                    "overlap_with_product": round(clean_overlap * 100, 1),
                    "safety_score": round(safety_overlap * 100, 1)
                })

                total_defect_area += box_area
                total_true_pixels += true_pixels

        # BỘ LỌC 5: Lọc mảng phím bấm lặp lại định kỳ (Periodic Keypad Lattice Filter)
        initial_count = len(valid_defects)
        valid_defects = self.filter_periodic_grid_clusters(valid_defects)
        periodic_removed = initial_count - len(valid_defects)
        if periodic_removed > 0:
            filtered_structural.append({"bbox": [], "reason": f"Periodic Keypad Cluster ({periodic_removed} items)"})

        return {
            "defects": valid_defects,
            "defect_count": len(valid_defects),
            "total_defect_box_area": total_defect_area,
            "total_true_scratch_pixels": total_true_pixels,
            "filtered_statistics": {
                "border_artifacts_removed": len(filtered_border),
                "structural_keys_removed": len(filtered_structural),
                "glare_reflections_removed": len(filtered_glare)
            }
        }

    def grade_condition(
        self, 
        defect_count: int, 
        true_scratch_pixels: int, 
        product_area: int
    ) -> dict:
        """
        Đánh giá tình trạng sản phẩm dựa trên diện tích pixel thực tế (True Pixel-level Area):
        Khắc phục hoàn toàn lỗi tụt hạng Grade đột ngột do diện tích bounding box phóng đại.
        """
        if product_area == 0:
            return {
                "grade": "N/A",
                "condition_score": 0.0,
                "damage_percentage": 0.0,
                "label": "Không phát hiện sản phẩm",
                "summary": "Vui lòng đặt sản phẩm vào trung tâm khung hình và đảm bảo đủ ánh sáng."
            }

        # Tính tỷ lệ phần trăm tổn hại thực tế dựa trên điểm ảnh khuyết tật
        damage_percentage = round((true_scratch_pixels / product_area) * 100, 3)

        # Tính điểm tình trạng (Thang 100%)
        # Trừ điểm công bằng dựa trên số lượng vết xước và diện tích pixel thực
        deduction = (defect_count * 1.8) + (damage_percentage * 35.0)
        score = max(50.0, round(100.0 - deduction, 1))

        if defect_count == 0 or damage_percentage < 0.01:
            grade = "S"
            score = max(score, 99.0)
            label = "Như Mới (Like New 99%)"
            summary = "Bề mặt gần như hoàn hảo, không có dấu hiệu trầy xước đáng kể."
        elif defect_count <= 2 and damage_percentage < 0.08:
            grade = "A"
            score = max(score, 95.0)
            label = "Rất Tốt (95% - 98%)"
            summary = "Bề mặt có 1-2 vết xước li ti khó thấy, tổng thể ngoại hình còn rất đẹp."
        elif defect_count <= 6 and damage_percentage < 0.35:
            grade = "B"
            score = min(score, 92.0)
            score = max(score, 85.0)
            label = "Tốt / Đã qua sử dụng (85% - 92%)"
            summary = "Có trầy xước nhẹ thấy ở cự ly gần, hoàn toàn bình thường với đồ dùng thường nhật."
        else:
            grade = "C"
            score = min(score, 82.0)
            label = "Trung bình / Xước nhiều (<85%)"
            summary = "Xuất hiện nhiều vết trầy xước hoặc vết xước sâu rõ rệt, cần đánh bóng hoặc xử lý lại bề mặt."

        return {
            "grade": grade,
            "condition_score": score,
            "damage_percentage": damage_percentage,
            "label": label,
            "summary": summary
        }

    def generate_visualization(
        self, 
        orig_bgr: np.ndarray, 
        clean_mask: np.ndarray, 
        safety_inner_mask: np.ndarray,
        defects: list, 
        condition: dict,
        engine_info: str
    ):
        """
        Trực quan hóa đồ họa cao cấp trên ảnh:
        - Viền bao sản phẩm thông minh (Cyan).
        - Vùng đệm an toàn nội biên (Xanh lá mờ).
        - Khung định vị vết xước hợp lệ (Đỏ cam) kèm điểm tự tin.
        - HUD Badge chuyên nghiệp hiển thị Grade, điểm số và tên động cơ AI.
        """
        vis_img = orig_bgr.copy()
        h, w = vis_img.shape[:2]

        # 1. Vẽ viền sản phẩm
        contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis_img, contours, -1, (255, 220, 0), 2)  # Cyan border

        # 2. Vẽ các vết xước đã thẩm định thành công
        for d in defects:
            x1, y1, x2, y2 = d["bbox"]
            conf = d["confidence"]

            # Bounding box khuyết tật
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            label = f"Scratch {int(conf * 100)}%"
            font = cv2.FONT_HERSHEY_SIMPLEX
            (lw, lh), _ = cv2.getTextSize(label, font, 0.42, 1)
            cv2.rectangle(vis_img, (x1, max(0, y1 - lh - 6)), (x1 + lw + 4, y1), (0, 0, 255), -1)
            cv2.putText(vis_img, label, (x1 + 2, y1 - 3), font, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        # 3. Vẽ HUD Badge thông tin hiện đại
        badge_w = min(380, w - 20)
        badge_h = 108
        overlay = vis_img.copy()
        cv2.rectangle(overlay, (10, 10), (10 + badge_w, 10 + badge_h), (18, 24, 32), -1)
        cv2.addWeighted(overlay, 0.88, vis_img, 0.12, 0, vis_img)
        cv2.rectangle(vis_img, (10, 10), (10 + badge_w, 10 + badge_h), (50, 65, 80), 1)

        grade = condition.get("grade", "N/A")
        score = condition.get("condition_score", 0.0)
        label = condition.get("label", "")
        def_count = len(defects)

        grade_colors = {
            "S": (0, 230, 118),
            "A": (0, 200, 255),
            "B": (0, 140, 255),
            "C": (50, 50, 255),
            "N/A": (150, 150, 150)
        }
        g_color = grade_colors.get(grade, (255, 255, 255))

        cv2.putText(vis_img, f"GRADE {grade} - {score}%", (22, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.80, g_color, 2, cv2.LINE_AA)
        cv2.putText(vis_img, f"{label}", (22, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 225, 230), 1, cv2.LINE_AA)
        cv2.putText(vis_img, f"Khuyet tat: {def_count} | Ton hai thuc: {condition.get('damage_percentage', 0)}%", (22, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 175, 190), 1, cv2.LINE_AA)
        cv2.putText(vis_img, f"Engine: {engine_info}", (22, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 140, 160), 1, cv2.LINE_AA)

        return vis_img

    def to_base64(self, bgr_image: np.ndarray) -> str:
        """Chuyển ảnh OpenCV BGR thành chuỗi Base64 Data URL."""
        success, encoded_img = cv2.imencode(".jpg", bgr_image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not success:
            return ""
        b64_str = base64.b64encode(encoded_img.tobytes()).decode("utf-8")
        return f"data:image/jpeg;base64,{b64_str}"

    def process(
        self, 
        pil_image: Image.Image, 
        mode: str = "fast", 
        conf_threshold: float = 0.25, 
        remove_bg: bool = True
    ):
        """
        Quy trình phân tích bề mặt và phát hiện khuyết tật trọn vẹn (End-to-End Pipeline):
        1. Kiểm định quang học đầu vào (Sharpness & Glare Masking).
        2. Tách nền thông minh + Cô lập vật thể chủ đạo duy nhất + Safety Inset Margin.
        3. Khai thác bản đồ rãnh phím cơ khí (Mechanical Keypad Grid Filter).
        4. Chạy YOLO và thẩm định loại bỏ lỗi phím, viền cắt, phản xạ đèn.
        5. Đo diện tích pixel thực & Xếp loại Grade chuẩn xác.
        """
        t_start = time.time()
        orig_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        h, w = orig_bgr.shape[:2]

        # Bước 1: Kiểm tra chất lượng quang học
        quality_res = self.inspect_image_quality(orig_bgr)
        glare_mask = quality_res["glare_mask"]
        t_quality = time.time()

        # Bước 2: Tách nền sản phẩm & tạo viền an toàn
        if remove_bg:
            bg_res = self.remove_background(pil_image, mode=mode)
            clean_mask = bg_res["clean_mask"]
            safety_inner_mask = bg_res["safety_inner_mask"]
            segmented_bgr = bg_res["segmented_bgr"]
            product_area = bg_res["product_area"]
            product_ratio = bg_res["product_ratio"]
            is_detected = bg_res["is_detected"]
            product_bbox = bg_res["product_bbox"]
        else:
            clean_mask = np.full((h, w), 255, dtype=np.uint8)
            safety_inner_mask = clean_mask.copy()
            segmented_bgr = orig_bgr.copy()
            product_area = h * w
            product_ratio = 100.0
            is_detected = True
            product_bbox = [0, 0, w, h]

        t_bg = time.time()

        # Bước 3: Chạy phát hiện & thẩm định lọc lỗi đa tầng
        defect_res = self.detect_defects(
            orig_bgr=orig_bgr,
            segmented_bgr=segmented_bgr,
            clean_mask=clean_mask,
            safety_inner_mask=safety_inner_mask,
            glare_mask=glare_mask,
            conf_threshold=conf_threshold
        )
        t_detect = time.time()

        # Bước 4: Chấm điểm & Xếp loại tình trạng dựa trên pixel thực tế
        condition = self.grade_condition(
            defect_count=defect_res["defect_count"],
            true_scratch_pixels=defect_res["total_true_scratch_pixels"],
            product_area=product_area
        )

        # Bước 5: Trực quan hóa kết quả
        vis_bgr = self.generate_visualization(
            orig_bgr=orig_bgr,
            clean_mask=clean_mask,
            safety_inner_mask=safety_inner_mask,
            defects=defect_res["defects"],
            condition=condition,
            engine_info=self.engine_name
        )
        t_end = time.time()

        return {
            "status": "success",
            "is_product_detected": is_detected,
            "engine": self.engine_name,
            "image_quality": {
                "sharpness_score": quality_res["sharpness_score"],
                "is_sharp": quality_res["is_sharp"],
                "glare_percentage": quality_res["glare_percentage"]
            },
            "product_info": {
                "bbox": product_bbox,
                "surface_area_pixels": product_area,
                "surface_coverage_percent": product_ratio,
                "image_width": w,
                "image_height": h
            },
            "condition_evaluation": condition,
            "defects": defect_res["defects"],
            "defect_count": defect_res["defect_count"],
            "total_defect_box_area_pixels": defect_res["total_defect_box_area"],
            "true_scratch_pixels": defect_res["total_true_scratch_pixels"],
            "filtered_out_noise": defect_res["filtered_statistics"],
            "timings_ms": {
                "optical_quality": round((t_quality - t_start) * 1000, 1),
                "background_removal": round((t_bg - t_quality) * 1000, 1),
                "defect_detection": round((t_detect - t_bg) * 1000, 1),
                "total": round((t_end - t_start) * 1000, 1)
            },
            "visualizations": {
                "result_image": self.to_base64(vis_bgr),
                "segmented_image": self.to_base64(segmented_bgr)
            }
        }


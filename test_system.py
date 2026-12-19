"""
Kịch bản kiểm thử toàn diện hệ thống quét sản phẩm và phát hiện khuyết tật (System Verification Suite)
"""
import unittest
import numpy as np
import cv2
from PIL import Image
import os
from pipeline import ProductDefectPipeline


class TestProductDefectPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        print("\n[Test] Đang khởi tạo Pipeline...")
        cls.pipeline = ProductDefectPipeline(weights_path="weights.pt", use_onnx=True)
        print(f"[Test] Pipeline đã sẵn sàng với Engine: {cls.pipeline.engine_name}")

    def test_01_engine_loaded(self):
        """Kiểm tra mô hình và engine thực thi"""
        self.assertIsNotNone(self.pipeline.model)
        self.assertIn("ONNX", self.pipeline.engine_name)

    def test_02_sharpness_and_glare_detection(self):
        """Kiểm tra bộ lọc quang học: Độ sắc nét và Lóa sáng"""
        # Tạo ảnh sắc nét
        sharp_img = np.zeros((200, 200, 3), dtype=np.uint8)
        for i in range(10, 190, 10):
            cv2.line(sharp_img, (i, 10), (i, 190), (255, 255, 255), 2)
            
        qual_sharp = self.pipeline.inspect_image_quality(sharp_img)
        self.assertTrue(qual_sharp["is_sharp"])
        self.assertGreater(qual_sharp["sharpness_score"], 65.0)

        # Tạo ảnh lóa sáng phản chiếu đèn
        glare_img = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.circle(glare_img, (50, 50), 30, (255, 255, 255), -1)
        qual_glare = self.pipeline.inspect_image_quality(glare_img)
        self.assertGreater(qual_glare["glare_percentage"], 15.0)

    def test_03_mechanical_key_and_groove_filter(self):
        """Kiểm tra bộ lọc cấu trúc cơ khí: Khử rãnh phím và nút phím bấm"""
        # 1. Rãnh phím thẳng cơ khí
        groove_patch = np.zeros((80, 80), dtype=np.uint8)
        cv2.line(groove_patch, (40, 5), (40, 75), 255, 2)
        is_mech, reason, _ = self.pipeline.check_is_mechanical_groove_or_key(groove_patch)
        self.assertTrue(is_mech)
        self.assertEqual(reason, "straight_groove_line")

        # 2. Viền nút phím vuông (Keycap perimeter)
        key_patch = np.zeros((60, 60), dtype=np.uint8)
        cv2.rectangle(key_patch, (4, 4), (56, 56), 255, 2)
        is_key, reason_k, _ = self.pipeline.check_is_mechanical_groove_or_key(key_patch)
        self.assertTrue(is_key)
        self.assertEqual(reason_k, "keycap_button_perimeter")

        # 3. Vết xước gồ ghề thật
        if os.path.exists("test/20042.png"):
            img_real = cv2.imread("test/20042.png", 0)
            defect_crop = img_real[247:340, 0:97]
            is_def_mech, reason_d, _ = self.pipeline.check_is_mechanical_groove_or_key(defect_crop)
            self.assertFalse(is_def_mech)
            self.assertEqual(reason_d, "valid_irregular_scratch")

    def test_04_true_scratch_pixel_extraction(self):
        """Kiểm tra thuật toán đo pixel thực tế thay vì lấy toàn bộ bounding box"""
        patch = np.zeros((50, 50), dtype=np.uint8)
        # Vẽ một vết xước mảnh
        pts = np.array([[10, 10], [20, 25], [30, 20], [40, 45]], np.int32)
        cv2.polylines(patch, [pts], False, 255, 1)

        pixels = self.pipeline.extract_true_scratch_pixels(patch, [0, 0, 50, 50])
        # Điểm ảnh thực phải nhỏ hơn diện tích box 2500 rất nhiều
        self.assertLess(pixels, 500)
        self.assertGreater(pixels, 0)

    def test_05_clean_product_pipeline(self):
        """Kiểm tra sản phẩm lành lặn đạt chuẩn Grade S"""
        if os.path.exists("test/20000.png"):
            img = Image.open("test/20000.png")
            res = self.pipeline.process(img, remove_bg=False)
            self.assertEqual(res["status"], "success")
            self.assertEqual(res["defect_count"], 0)
            self.assertEqual(res["condition_evaluation"]["grade"], "S")
            self.assertGreaterEqual(res["condition_evaluation"]["condition_score"], 99.0)

    def test_06_defective_product_pipeline(self):
        """Kiểm tra sản phẩm có lỗi phát hiện chuẩn xác khuyết tật"""
        if os.path.exists("test/20042.png"):
            img = Image.open("test/20042.png")
            res = self.pipeline.process(img, remove_bg=False, conf_threshold=0.25)
            self.assertEqual(res["status"], "success")
            self.assertGreaterEqual(res["defect_count"], 1)
            self.assertIn(res["condition_evaluation"]["grade"], ["B", "C"])
            self.assertGreater(res["true_scratch_pixels"], 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)

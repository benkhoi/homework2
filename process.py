import time
import cv2
import numpy as np
import os

# Import tất cả các class bộ lọc từ thư mục Week2
from Week2_Filtering.Week2_Ex1_Grayscale import GrayscaleProcessor
from Week2_Filtering.Week2_Ex2_Gaussian import GaussianProcessor
from Week2_Filtering.Week2_Ex3_Median import MedianProcessor
from Week2_Filtering.Week2_Ex4_SobelX import SobelXProcessor
from Week2_Filtering.Week2_Ex5_Laplacian import LaplacianProcessor
from Week2_Filtering.Week2_Ex6_Sharpen import SharpenProcessor
from Week2_Filtering.Week2_Ex7_Bilateral import BilateralProcessor
from Week2_Filtering.Week2_Ex8_Threshold import ThresholdProcessor
from Week2_Filtering.Week2_Ex9_Erosion import ErosionProcessor
from Week2_Filtering.Week2_Ex10_Dilation import DilationProcessor

class ImageProcessor:
    def __init__(self):
        # Khởi tạo tất cả các bộ lọc
        self.grayscale = GrayscaleProcessor()
        self.gaussian = GaussianProcessor()
        self.median = MedianProcessor()
        self.sobelx = SobelXProcessor()
        self.laplacian = LaplacianProcessor()
        self.sharpen = SharpenProcessor()
        self.bilateral = BilateralProcessor()
        self.threshold = ThresholdProcessor()
        self.erosion = ErosionProcessor()
        self.dilation = DilationProcessor()

    def capture_and_save_image(self, bgr_img, filename):
        """Lưu ảnh vào thư mục CapturedImage"""
        try:
            if bgr_img is None: return False
            save_dir = "CapturedImage"
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            
            # Thêm timestamp vào tên file để không bị ghi đè
            timestamp = int(time.time())
            full_name = f"{timestamp}_{filename}"
            save_path = os.path.join(save_dir, full_name)
            
            cv2.imwrite(save_path, bgr_img)
            return True
        except Exception as e:
            print("Error saving image:", e)
            return False

    def process_frame(self, bgr_img):
        if bgr_img is None:
            raise ValueError("Input frame is None")
        
        start_time = time.perf_counter()
        results = {}
        processed_img = bgr_img.copy() # Mặc định là ảnh gốc

        # =======================================================
        FILTER_NAME = 'dilation' # CHỌN BỘ LỌC ĐỂ CHẠY Ở ĐÂY
        # Đổi tên này thành: 'grayscale', 'gaussian', 'median', 'sobel', 
        # 'laplacian', 'sharpen', 'bilateral', 'threshold', 'erosion', 'dilation'
        # =======================================================
        FILTER_NAME = 'dilation'  # <--- SỬA DÒNG NÀY ĐỂ ĐỔI BÀI TẬP
        
        try:
            if FILTER_NAME == 'grayscale':
                processed_img = self.grayscale.convert_to_grayscale(bgr_img)
            elif FILTER_NAME == 'gaussian':
                processed_img = self.gaussian.apply_gaussian_filter(bgr_img)
            elif FILTER_NAME == 'median':
                processed_img = self.median.apply_median_filter(bgr_img)
            elif FILTER_NAME == 'sobel':
                processed_img = self.sobelx.apply_sobel_x(bgr_img)
            elif FILTER_NAME == 'laplacian':
                processed_img = self.laplacian.apply_laplacian(bgr_img)
            elif FILTER_NAME == 'sharpen':
                processed_img = self.sharpen.apply_sharpen(bgr_img)
            elif FILTER_NAME == 'bilateral':
                processed_img = self.bilateral.apply_bilateral(bgr_img)
            elif FILTER_NAME == 'threshold':
                processed_img = self.threshold.apply_threshold(bgr_img)
            elif FILTER_NAME == 'erosion':
                processed_img = self.erosion.apply_erosion(bgr_img)
            elif FILTER_NAME == 'dilation':
                processed_img = self.dilation.apply_dilation(bgr_img)
            
            # Lưu ảnh kết quả để nộp báo cáo
            self.capture_and_save_image(processed_img, f"Result_{FILTER_NAME}.jpg")

        except Exception as e:
            print(f"Error processing {FILTER_NAME}: {e}")
            processed_img = bgr_img # Fallback về ảnh gốc nếu lỗi

        process_time_ms = (time.perf_counter() - start_time) * 1000
        
        # Thêm thông tin vào results để hiển thị lên web nếu cần
        results['filter_used'] = FILTER_NAME
        
        return processed_img, results, process_time_ms
import numpy as np
import cv2

class ChangeDetectionModel:
    """
    Numpy/OpenCV-based change detection replacing U-Net.
    Uses pixel-wise difference + adaptive thresholding to produce a binary change mask.
    """
    def __init__(self, threshold=30):
        self.threshold = threshold

    def predict(self, past_img_bgr, present_img_bgr):
        """
        Takes two BGR images (numpy arrays) and returns a binary change mask (0/1).
        """
        # Convert both to grayscale
        past_gray = cv2.cvtColor(past_img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        present_gray = cv2.cvtColor(present_img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # Absolute pixel difference
        diff = np.abs(present_gray - past_gray)

        # Blur to remove noise
        diff_blurred = cv2.GaussianBlur(diff, (5, 5), 0)

        # Threshold to binary mask
        _, binary_mask = cv2.threshold(diff_blurred.astype(np.uint8), self.threshold, 1, cv2.THRESH_BINARY)

        # Morphological cleanup
        kernel = np.ones((3, 3), np.uint8)
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
        binary_mask = cv2.dilate(binary_mask, kernel, iterations=1)

        return binary_mask

def get_unet_model():
    return ChangeDetectionModel(threshold=30)

import numpy as np
import cv2

class ChangeClassifier:
    """
    Color-heuristic classifier replacing the CNN.
    - Brown/dark tones -> Logging
    - Grey/white tones -> Construction
    - Orange/yellow tones -> Natural (fire/drought)
    """

    def classify_crop(self, crop_bgr):
        """
        Given a BGR crop, returns (class_label, confidence).
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return "Unknown", 0.0

        # Resize for consistent analysis
        crop = cv2.resize(crop_bgr, (32, 32))

        # Convert to HSV for color analysis
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mean_hsv = hsv.mean(axis=(0, 1))  # H, S, V
        mean_bgr = crop.mean(axis=(0, 1))  # B, G, R

        h, s, v = mean_hsv
        b, g, r = mean_bgr

        # --- Heuristic rules ---

        # Grey = Low saturation + mid value -> Construction
        if s < 40 and 60 < v < 220:
            return "Construction", round(float(1.0 - s / 100), 2)

        # Orange/Yellow (fire/drought): Hue 10-35, moderate saturation
        if 10 <= h <= 35 and s > 60:
            return "Natural", round(float(s / 255), 2)

        # Brown: Reddish but dark. Hue 0-20 or 160-180, low-mid value
        if (h <= 20 or h >= 160) and v < 150 and s > 30:
            return "Logging", round(float(v / 255), 2)

        # Greener -> probably false positive, label Logging (vegetation loss)
        if g > r and g > b:
            return "Logging", 0.5

        return "Logging", 0.4

def get_classifier_model():
    return ChangeClassifier()

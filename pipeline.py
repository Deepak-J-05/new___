import numpy as np
import cv2
import json
import os

from utils.preprocessing import preprocess_image, load_image_bgr
from models.unet import get_unet_model
from models.classifier import get_classifier_model
from models.risk_predictor import get_risk_predictor

class EncroachmentPipeline:
    def __init__(self):
        self.change_detector = get_unet_model()
        self.classifier = get_classifier_model()
        self.risk_predictor = get_risk_predictor()

        self.feedback_file = "data/feedback.json"
        os.makedirs("data", exist_ok=True)
        if not os.path.exists(self.feedback_file):
            with open(self.feedback_file, 'w') as f:
                json.dump([], f)

    def _extract_crops_and_bboxes(self, binary_mask, present_bgr):
        """
        Finds contours in the binary change mask and extracts bounding boxes + crops.
        """
        mask_uint8 = (binary_mask * 255).astype(np.uint8)
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        results = []
        for contour in contours:
            if cv2.contourArea(contour) < 50:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            crop = present_bgr[y:y+h, x:x+w]
            results.append({'bbox': (x, y, w, h), 'crop': crop})

        return results

    def run_inference(self, past_path, present_path, dist_road=1000, dist_village=5000, prior_rate=0.2):
        """Full end-to-end inference pipeline."""

        # 1. Load images
        past_bgr = load_image_bgr(past_path)
        present_bgr = load_image_bgr(present_path)

        # Resize both to same size
        target = (256, 256)
        past_bgr = cv2.resize(past_bgr, target)
        present_bgr = cv2.resize(present_bgr, target)

        # 2. Change Detection
        binary_mask = self.change_detector.predict(past_bgr, present_bgr)

        # 3. Extract regions and classify
        regions = self._extract_crops_and_bboxes(binary_mask, present_bgr)

        detections = []
        for region in regions:
            label, confidence = self.classifier.classify_crop(region['crop'])
            detections.append({
                'bbox': region['bbox'],
                'class': label,
                'confidence': float(confidence)
            })

        # 4. Risk prediction
        risk_score = self.risk_predictor.predict_risk(dist_road, dist_village, prior_rate)

        return {
            'change_mask': binary_mask,
            'detections': detections,
            'risk_score': float(risk_score)
        }

    def save_feedback(self, past_path, present_path, is_correct, user_notes):
        entry = {
            "past": past_path,
            "present": present_path,
            "is_correct": is_correct,
            "notes": user_notes
        }
        with open(self.feedback_file, 'r') as f:
            data = json.load(f)
        data.append(entry)
        with open(self.feedback_file, 'w') as f:
            json.dump(data, f, indent=4)

import os
import cv2
import numpy as np

def create_overlay(image_bgr, mask, alpha=0.5, color=(0, 0, 255)): # Red for default change
    """
    Overlays a binary mask onto a BGR image.
    """
    overlay = image_bgr.copy()
    
    # Where mask is 1 (or 255 depending on how it's passed), apply color
    mask_bool = mask > 0.5 if mask.max() <= 1.0 else mask > 127
    
    overlay[mask_bool] = color
    
    # Blend with original
    blended = cv2.addWeighted(overlay, alpha, image_bgr, 1 - alpha, 0)
    return blended

def draw_bounding_boxes(image_bgr, bounding_boxes):
    """
    Draws bounding boxes with labels.
    bounding_boxes format: list of dicts: {'bbox': (x, y, w, h), 'class': str, 'conf': float}
    """
    img_draw = image_bgr.copy()
    
    # Class colors
    colors = {
        'Logging': (19, 69, 139),     # Brown
        'Construction': (128, 128, 128), # Grey
        'Natural': (0, 165, 255),       # Orange
        'Unknown': (0, 0, 255)
    }
    
    for bb_info in bounding_boxes:
        x, y, w, h = bb_info['bbox']
        label = bb_info['class']
        
        color = colors.get(label, colors['Unknown'])
        
        # Draw box
        cv2.rectangle(img_draw, (x, y), (x + w, y + h), color, 2)
        
        # Draw label background and text
        cv2.rectangle(img_draw, (x, y - 20), (x + w, y), color, -1)
        cv2.putText(img_draw, label, (x + 2, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
    return img_draw

def generate_risk_heatmap(image_shape, risk_score):
    """
    Generates a simple heatmap overlay based on risk score.
    In a real app, this would be spatially distributed. For simplicity, we apply a global overlay.
    """
    # Create colormap gradient based on risk
    heatmap = np.zeros((*image_shape[:2], 3), dtype=np.uint8)
    
    # High risk -> Reddish, Low risk -> Greenish
    if risk_score > 0.7:
        heatmap[:] = (0, 0, 255) # Red
    elif risk_score > 0.4:
        heatmap[:] = (0, 165, 255) # Orange
    else:
        heatmap[:] = (0, 255, 0) # Green
        
    return heatmap

import numpy as np
import cv2

def load_image_bgr(image_path, target_size=(256, 256)):
    """Loads an image from disk as a BGR numpy array and resizes it."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Image not found at {image_path}")
    return cv2.resize(img, target_size)

def calculate_ndvi(image_bgr):
    """
    Calculates a pseudo-NDVI from BGR image.
    Uses greenness index: (Green - Red) / (Green + Red + 1e-5)
    """
    b, g, r = cv2.split(image_bgr.astype(np.float32))
    ndvi = (g - r) / (g + r + 1e-5)
    return ndvi

def preprocess_image(image_path, target_size=(256, 256)):
    """
    Loads an image, resizes it, calculates NDVI, and returns both
    the BGR numpy array and the NDVI array.
    """
    img = load_image_bgr(image_path, target_size)
    ndvi = calculate_ndvi(img)
    return img, ndvi

def align_images(image1, image2):
    """
    Placeholder for image alignment (georeferencing/feature matching).
    Assuming images are already aligned for synthetic data.
    """
    return image1, image2

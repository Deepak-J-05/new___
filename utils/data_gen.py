import numpy as np
import cv2
import os

def generate_synthetic_data(output_dir="data", num_samples=5):
    """
    Generates synthetic satellite image pairs (past and present) and corresponding change masks
    for testing the detection pipeline.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    for i in range(num_samples):
        # Base image: Mostly green (forest) with some brown (earth) and blue (water)
        past_image = np.zeros((256, 256, 3), dtype=np.uint8)
        past_image[:] = [34, 139, 34]  # Forest green
        
        # Add some random noise to make it look slightly realistic
        noise = np.random.normal(0, 10, (256, 256, 3)).astype(np.int8)
        past_image = np.clip(past_image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        # Add a river
        cv2.fillPoly(past_image, [np.array([[0, 50], [100, 150], [256, 200], [256, 220], [100, 170], [0, 70]])], [255, 0, 0])
        
        present_image = past_image.copy()
        change_mask = np.zeros((256, 256), dtype=np.uint8)
        classification_mask = np.zeros((256, 256), dtype=np.uint8) # 0: None, 1: Logging, 2: Construction, 3: Natural
        
        # Introduce changes for present image
        
        # 1. Logging (vegetation loss -> brown area) - class 1
        x, y, w, h = np.random.randint(20, 100), np.random.randint(20, 100), np.random.randint(30, 60), np.random.randint(30, 60)
        present_image[y:y+h, x:x+w] = [19, 69, 139] # Brown (OpenCV uses BGR, so [B, G, R])
        change_mask[y:y+h, x:x+w] = 1
        classification_mask[y:y+h, x:x+w] = 1
        
        # 2. Construction (grey structures) - class 2
        x, y, w, h = np.random.randint(150, 200), np.random.randint(150, 200), np.random.randint(20, 40), np.random.randint(20, 40)
        present_image[y:y+h, x:x+w] = [128, 128, 128] # Grey
        change_mask[y:y+h, x:x+w] = 1
        classification_mask[y:y+h, x:x+w] = 2
        
        # 3. Natural cause (e.g., small fire/drought area) - class 3
        x, y, w, h = np.random.randint(50, 200), np.random.randint(20, 80), np.random.randint(15, 30), np.random.randint(15, 30)
        present_image[y:y+h, x:x+w] = [0, 140, 255] # Orange/Burnt
        change_mask[y:y+h, x:x+w] = 1
        classification_mask[y:y+h, x:x+w] = 3

        # Save images
        cv2.imwrite(os.path.join(output_dir, f"past_{i}.png"), past_image)
        cv2.imwrite(os.path.join(output_dir, f"present_{i}.png"), present_image)
        cv2.imwrite(os.path.join(output_dir, f"mask_{i}.png"), change_mask * 255)
        np.save(os.path.join(output_dir, f"class_mask_{i}.npy"), classification_mask)

    print(f"Generated {num_samples} synthetic samples in {output_dir}")

if __name__ == "__main__":
    generate_synthetic_data()

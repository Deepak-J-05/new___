from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
import tempfile
import cv2
from pipeline import EncroachmentPipeline
from utils.visualization import create_overlay, draw_bounding_boxes, generate_risk_heatmap
import base64
import numpy as np

app = Flask(__name__, static_folder='static', template_folder='templates')
CORS(app) # Enable CORS for React frontend

# Initialize pipeline once
pipeline = EncroachmentPipeline()

@app.route('/')
def serve_index():
    return send_file('templates/index.html')

def image_to_base64(img_bgr):
    _, buffer = cv2.imencode('.png', img_bgr)
    img_b64 = base64.b64encode(buffer).decode('utf-8')
    return img_b64

@app.route('/api/detect', methods=['POST'])
def detect():
    if 'past_image' not in request.files or 'present_image' not in request.files:
        return jsonify({'error': 'Missing past or present image'}), 400
        
    past_file = request.files['past_image']
    present_file = request.files['present_image']
    
    dist_road = float(request.form.get('dist_road', 1000))
    dist_village = float(request.form.get('dist_village', 5000))
    prior_rate = float(request.form.get('prior_rate', 0.2))

    # Save to temp files
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as past_temp:
        past_file.save(past_temp.name)
        past_path = past_temp.name
        
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as present_temp:
        present_file.save(present_temp.name)
        present_path = present_temp.name

    try:
        # Run inference
        results = pipeline.run_inference(
            past_path=past_path,
            present_path=present_path,
            dist_road=dist_road,
            dist_village=dist_village,
            prior_rate=prior_rate
        )
        
        mask = results['change_mask']
        detections = results['detections']
        risk_score = results['risk_score']
        
        # Load present image for visualization rendering
        present_bgr = cv2.imread(present_path)
        
        # Create Result Overlay
        overlay_img = create_overlay(present_bgr, mask)
        final_img = draw_bounding_boxes(overlay_img, detections)
        
        # Create Heatmap Overlay
        heatmap = generate_risk_heatmap(present_bgr.shape, risk_score)
        
        # Encode as Base64 for JSON response
        final_base64 = image_to_base64(final_img)
        heatmap_base64 = image_to_base64(heatmap)
        
        # Cleanup temp
        os.remove(past_path)
        os.remove(present_path)
        
        return jsonify({
            'success': True,
            'result_image': f"data:image/png;base64,{final_base64}",
            'heatmap_image': f"data:image/png;base64,{heatmap_base64}",
            'detections': detections,
            'risk_score': risk_score
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/feedback', methods=['POST'])
def submit_feedback():
    data = request.json
    pipeline.save_feedback(
        data.get('past_path', 'unknown'), 
        data.get('present_path', 'unknown'), 
        data.get('is_correct'), 
        data.get('notes', '')
    )
    return jsonify({'success': True})

if __name__ == '__main__':
    app.run(debug=True, port=5000)

import streamlit as st
import cv2
import numpy as np
import os
import tempfile
from PIL import Image

# Import our custom modules
from pipeline import EncroachmentPipeline
from utils.visualization import create_overlay, draw_bounding_boxes, generate_risk_heatmap

# Set page config
st.set_page_config(
    page_title="Forest Encroachment Detection",
    page_icon="🌲",
    layout="wide"
)

# Initialize pipeline once
@st.cache_resource
def load_pipeline():
    return EncroachmentPipeline()

pipeline = load_pipeline()

# Title and Description
st.title("🌲 Forest Encroachment Detection System")
st.markdown("""
This system detects illegal activities in protected forest areas by comparing temporal satellite imagery.
Upload past and present images to see the AI-detected changes classified into Logging, Construction, or Natural causes.
""")

# Sidebar for inputs
st.sidebar.header("Data Input")

upload_past = st.sidebar.file_uploader("Upload Past Image", type=["png", "jpg", "jpeg", "tif", "tiff"])
upload_present = st.sidebar.file_uploader("Upload Present Image", type=["png", "jpg", "jpeg", "tif", "tiff"])

st.sidebar.markdown("---")
st.sidebar.header("Risk Predictor Features")
dist_road = st.sidebar.slider("Distance to nearest road (meters)", 100, 10000, 1000)
dist_village = st.sidebar.slider("Distance to nearest village (meters)", 100, 15000, 5000)
prior_rate = st.sidebar.slider("Historical Encroachment Rate (0-1)", 0.0, 1.0, 0.2)

def save_uploaded_file(uploaded_file):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as f:
            f.write(uploaded_file.getbuffer())
            return f.name
    except Exception as e:
        return None

if upload_past and upload_present:
    # 1. Save uploaded files to temp locations
    past_path = save_uploaded_file(upload_past)
    present_path = save_uploaded_file(upload_present)
    
    # 2. Display Original Images Side-by-Side
    st.subheader("Input Imagery")
    col1, col2 = st.columns(2)
    
    past_img_disp = Image.open(upload_past)
    present_img_disp = Image.open(upload_present)
    
    with col1:
        st.image(past_img_disp, caption="Past (Reference)", use_container_width=True)
    with col2:
        st.image(present_img_disp, caption="Present", use_container_width=True)
        
    # 3. Process Button
    if st.button("Detect Encroachment", type="primary"):
        with st.spinner("Analyzing imagery..."):
            # Load BGR for visualization
            present_bgr = cv2.imread(present_path)
            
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
            
            # Create Visualizations
            # a) Overlay mask on present image
            overlay_img = create_overlay(present_bgr, mask)
            # b) Draw bounding boxes
            final_img = draw_bounding_boxes(overlay_img, detections)
            # Convert back to RGB for Streamlit
            final_img_rgb = cv2.cvtColor(final_img, cv2.COLOR_BGR2RGB)
            
            # c) Risk heatmap
            heatmap = generate_risk_heatmap(present_bgr.shape, risk_score)
            
            # Display Results
            st.markdown("---")
            st.subheader("Analysis Results")
            
            res_col1, res_col2 = st.columns([2, 1])
            
            with res_col1:
                st.image(final_img_rgb, caption="Change Detections & Classifications", use_container_width=True)
                
            with res_col2:
                # Metrics
                st.metric("Total Changes Detected", len(detections))
                
                # Breakdown
                logging_count = sum(1 for d in detections if d['class'] == 'Logging')
                const_count = sum(1 for d in detections if d['class'] == 'Construction')
                nat_count = sum(1 for d in detections if d['class'] == 'Natural')
                
                st.write(f"🪓 **Logging incidents:** {logging_count}")
                st.write(f"🏗️ **Construction incidents:** {const_count}")
                st.write(f"🔥 **Natural causes:** {nat_count}")
                
                st.markdown("---")
                
                # Risk Prediction
                risk_color = "red" if risk_score > 0.7 else "orange" if risk_score > 0.4 else "green"
                st.markdown(f"### Predicted Future Risk: :{risk_color}[**{risk_score*100:.1f}%**]")
                st.image(heatmap, caption="Global Risk Heatmap", use_container_width=True)
                
            # Feedback Loop System
            st.markdown("---")
            st.subheader("Expert Feedback Loop")
            st.write("Help improve the model by confirming these detections in the field.")
            
            with st.form("feedback_form"):
                is_correct = st.radio("Were these detections accurate?", ("Yes", "Partial", "No"))
                notes = st.text_area("Additional Notes (optional)")
                submitted = st.form_submit_button("Submit Feedback")
                
                if submitted:
                    pipeline.save_feedback(past_path, present_path, is_correct, notes)
                    st.success("Feedback recorded successfully. Thank you!")
            
    # Cleanup temp files when done if necessary (Streamlit might handle this depending on deployment)
else:
    st.info("👈 Please upload both a Past and Present image from the sidebar to begin analysis.")

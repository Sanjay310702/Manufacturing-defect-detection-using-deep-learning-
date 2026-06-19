import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import streamlit as st
import tempfile

# ================= CONFIGURATION =================
# Set page layout to wide for a better dashboard feel
st.set_page_config(page_title="Defect Detection Dashboard", page_icon="🏭", layout="wide")

# Apply some custom CSS for a colorful, professional look
st.markdown("""
    <style>
    .big-font { font-size:24px !important; font-weight: bold; }
    .status-ok { color: #28a745; font-size: 28px; font-weight: bold; }
    .status-defect { color: #dc3545; font-size: 28px; font-weight: bold; text-shadow: 1px 1px 5px #ff9999; }
    div[data-testid="metric-container"] {
        background-color: #f0f2f6;
        border: 1px solid #e0e0e0;
        padding: 5% 10% 5% 10%;
        border-radius: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

# Default paths from your original script
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(CURRENT_DIR, r"C:\Users\sanjay\Downloads\casting_data\casting_data\casting_defect_model_fixed.h5")

# Settings
IMG_SIZE = (128, 128)
DETECTION_COOLDOWN = 30

@st.cache_resource # Cache the model so it doesn't reload on every UI interaction
def load_vision_model(model_path):
    if not os.path.exists(model_path):
        return None
    return load_model(model_path, compile=False)

def preprocess_frame(frame, target_size):
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized_frame = cv2.resize(gray_frame, target_size)
    normalized_frame = resized_frame / 255.0
    input_data = np.expand_dims(normalized_frame, axis=0) 
    input_data = np.expand_dims(input_data, axis=-1)
    return input_data

def main():
    # --- UI SIDEBAR ---
    st.sidebar.title("⚙️ Control Panel")
    
    st.sidebar.subheader("1. Data Source")
    source_option = st.sidebar.radio("Select Input Feed:", ("Upload Video", "Live Camera Feed"))
    
    video_file_buffer = None
    if source_option == "Upload Video":
        video_file_buffer = st.sidebar.file_uploader("Upload Conveyor Belt Video", type=["mp4", "avi", "mov"])

    st.sidebar.subheader("2. Detection Settings")
    confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.05)
    
    start_button = st.sidebar.button("▶️ Start Inspection", type="primary", use_container_width=True)
    stop_button = st.sidebar.button("⏹️ Stop Inspection", use_container_width=True)

    # --- UI MAIN PAGE ---
    st.title("🏭 Manufacturing Defect Detection System")
    st.markdown("Real-time automated quality inspection using Computer Vision.")

    # Top metrics row
    col1, col2, col3 = st.columns(3)
    status_metric = col1.empty()
    defect_count_metric = col2.empty()
    frame_metric = col3.empty()

    # Video display area
    st.markdown("### 📷 Live Inspection Feed")
    video_placeholder = st.empty()

    # Initialize UI state
    status_metric.markdown('<p class="big-font">Status: ⏳ Waiting...</p>', unsafe_allow_html=True)
    defect_count_metric.metric("Total Defects Found", 0)
    frame_metric.metric("Frames Processed", 0)

    # --- PROCESSING LOGIC ---
    if start_button:
        model = load_vision_model(DEFAULT_MODEL_PATH)
        if model is None:
            st.error(f"❌ Model not found at: {DEFAULT_MODEL_PATH}. Please check the path.")
            return

        # Handle Video Source
        if source_option == "Live Camera Feed":
            cap = cv2.VideoCapture(0) # Open default webcam/camera
        else:
            if video_file_buffer is not None:
                # Save uploaded file to a temporary file for OpenCV to read
                tfile = tempfile.NamedTemporaryFile(delete=False) 
                tfile.write(video_file_buffer.read())
                cap = cv2.VideoCapture(tfile.name)
            else:
                st.warning("Please upload a video file first.")
                return

        total_defects = 0
        cooldown_counter = 0
        frame_count = 0

        while cap.isOpened() and not stop_button:
            ret, frame = cap.read()
            if not ret:
                st.success("✅ End of video stream.")
                break

            frame_count += 1
            input_data = preprocess_frame(frame, IMG_SIZE)
            prediction_score = model.predict(input_data, verbose=0)[0][0]
            
            if prediction_score < confidence_threshold:
                label = "DEFECT"
                color = (255, 0, 0) # Red in RGB
                ui_status = '<p class="status-defect">Status: 🚨 DEFECT DETECTED</p>'
                
                if cooldown_counter == 0:
                    total_defects += 1
                    cooldown_counter = DETECTION_COOLDOWN 
            else:
                label = "OK"
                color = (0, 255, 0) # Green in RGB
                ui_status = '<p class="status-ok">Status: ✅ CLEAR</p>'

            if cooldown_counter > 0:
                cooldown_counter -= 1

            # Draw bounding box/text on the frame for visual feedback
            cv2.rectangle(frame, (10, 10), (250, 60), (0,0,0), -1)
            cv2.putText(frame, f"Conf: {prediction_score:.2f}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

            # Convert BGR (OpenCV) to RGB (Streamlit)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Update the Streamlit UI
            video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
            status_metric.markdown(ui_status, unsafe_allow_html=True)
            defect_count_metric.metric("Total Defects Found", total_defects)
            frame_metric.metric("Frames Processed", frame_count)

        cap.release()

if __name__ == "__main__":
    main()
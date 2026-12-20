import streamlit as st
import tensorflow as tf
import pydicom
import numpy as np
import cv2
import io

# Configuration Constants for Model 4 (Calibrated ResNet50)
MODEL_PATH = 'pneumonia_resnet_calibrated_production.keras'
THRESHOLD = 0.3011

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

try:
    model = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"Error loading model: {e}")

def preprocess_dicom(uploaded_file):
    # Read the DICOM file directly from the uploaded bytes
    ds = pydicom.dcmread(uploaded_file)
    img_array = ds.pixel_array

    # Normalize to 0-255
    img_normalized = ((img_array - np.min(img_array)) / (np.max(img_array) - np.min(img_array)) * 255.0).astype(np.uint8)

    # Resize to 64x64 (Model 4 input size)
    img_resized = cv2.resize(img_normalized, (64, 64), interpolation=cv2.INTER_AREA)

    # Convert to 3-channel grayscale
    img_3channel = np.stack([img_resized] * 3, axis=-1)

    # Normalize to [0.0, 1.0] for the model
    return img_3channel / 255.0

st.set_page_config(page_title="Pneumonia Detection App", layout="centered")
st.title("ģĳ Pneumonia Detection App")
st.write("Upload a Chest X-ray DICOM file to get a prediction from our production-grade Calibrated ResNet50 transfer learning model.")

uploaded_file = st.file_uploader("Choose a DICOM file (.dcm)", type=["dcm"])

if uploaded_file is not None and model_loaded:
    try:
        # Process Image
        processed_img = preprocess_dicom(uploaded_file)

        # Display Processed Image (scaled up for visibility)
        st.image(cv2.resize(processed_img, (256, 256), interpolation=cv2.INTER_NEAREST),
                 caption="Processed Input Image (64x64)", width=300)

        # Prediction
        st.write("Running inference...")
        input_tensor = np.expand_dims(processed_img, axis=0)
        prob = model.predict(input_tensor)[0][0]

        prediction = "Pneumonia (Positive)" if prob >= THRESHOLD else "Normal (Negative)"
        color = "red" if prob >= THRESHOLD else "green"

        st.markdown(f"### Prediction: **:{color}[{prediction}]**")
        st.markdown(f"**Probability of Pneumonia:** `{prob:.4f}`")
        st.markdown(f"*Decision Threshold applied: {THRESHOLD}*")

    except Exception as e:
        st.error(f"Error processing the file: {e}")

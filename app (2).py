import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load the model with caching to improve performance
@st.cache_resource
def load_model():
    return tf.keras.models.load_model('plant_disease_model.h5')

model = load_model()

# The 38 formatted class names from the PlantVillage dataset
CLASS_NAMES = ['Apple: Apple Scab', 'Apple: Black Rot', 'Apple: Cedar Apple Rust', 'Apple: Healthy', 'Blueberry: Healthy', 'Cherry (Including Sour): Powdery Mildew', 'Cherry (Including Sour): Healthy', 'Corn (Maize): Cercospora Leaf Spot Gray Leaf Spot', 'Corn (Maize): Common Rust ', 'Corn (Maize): Northern Leaf Blight', 'Corn (Maize): Healthy', 'Grape: Black Rot', 'Grape: Esca (Black Measles)', 'Grape: Leaf Blight (Isariopsis Leaf Spot)', 'Grape: Healthy', 'Orange: Haunglongbing (Citrus Greening)', 'Peach: Bacterial Spot', 'Peach: Healthy', 'Pepper, Bell: Bacterial Spot', 'Pepper, Bell: Healthy', 'Potato: Early Blight', 'Potato: Late Blight', 'Potato: Healthy', 'Raspberry: Healthy', 'Soybean: Healthy', 'Squash: Powdery Mildew', 'Strawberry: Leaf Scorch', 'Strawberry: Healthy', 'Tomato: Bacterial Spot', 'Tomato: Early Blight', 'Tomato: Late Blight', 'Tomato: Leaf Mold', 'Tomato: Septoria Leaf Spot', 'Tomato: Spider Mites Two-Spotted Spider Mite', 'Tomato: Target Spot', 'Tomato: Tomato Yellow Leaf Curl Virus', 'Tomato: Tomato Mosaic Virus', 'Tomato: Healthy']

# Streamlit UI Configuration
st.title("Live Plant Disease Detector 🌿")
st.write("Capture a photo of a leaf using your camera for instant disease identification.")

# Camera input for live detection
camera_image = st.camera_input("Take a picture of the leaf")

if camera_image is not None:
    # Load and Preprocess the captured image
    img = Image.open(camera_image).convert('RGB')
    st.image(img, caption='Captured Image', use_container_width=True)

    # Resize to 224x224 and normalize
    img_resized = img.resize((224, 224))
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Run model inference
    with st.spinner('Analyzing...'):
        preds = model.predict(img_array)
        class_idx = np.argmax(preds[0])
        confidence = np.max(preds[0]) * 100

        st.success(f"Prediction: {CLASS_NAMES[class_idx]}")
        st.info(f"Confidence: {confidence:.2f}%")
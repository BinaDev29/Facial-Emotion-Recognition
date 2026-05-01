import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import os

# --- PAGE CONFIG ---
st.set_page_config(page_title="Facial Emotion AI", page_icon="🎭", layout="centered")

# --- CUSTOM CSS FOR PREMIUM LOOK ---
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #ff4b4b;
        color: white;
        font-weight: bold;
    }
    .prediction-card {
        padding: 20px;
        border-radius: 10px;
        background-color: #1e2130;
        text-align: center;
        border: 1px solid #3d4156;
    }
    .emotion-text {
        font-size: 30px;
        font-weight: bold;
        color: #00ffcc;
    }
    </style>
    """, unsafe_allow_html=True)

# --- LOAD MODEL ---
MODEL_PATH = "emotion_model.h5"
EMOTIONS = ['Anger', 'Contempt', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprised']

@st.cache_resource
def get_model():
    if os.path.exists(MODEL_PATH):
        return load_model(MODEL_PATH)
    return None

model = get_model()

# --- HEADER ---
st.title("🎭 Facial Emotion Recognition")
st.markdown("Upload a photo and our AI will detect the emotion!")

# --- UI LAYOUT ---
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_container_width=True)
    
    if model is None:
        st.error("❌ Model file not found! Please run 'train_emotion.py' first.")
    else:
        if st.button("Detect Emotion"):
            with st.spinner("Analyzing..."):
                # Preprocess the image
                img = np.array(image.convert('L')) # Convert to Grayscale
                img = cv2.resize(img, (48, 48))
                img = img / 255.0
                img = img.reshape(1, 48, 48, 1)
                
                # Predict
                prediction = model.predict(img)
                max_index = np.argmax(prediction[0])
                emotion = EMOTIONS[max_index]
                confidence = prediction[0][max_index] * 100
                
                # Show results in a beautiful card
                st.markdown(f"""
                    <div class="prediction-card">
                        <p style="color: #ffffff; font-size: 18px;">Detected Emotion:</p>
                        <p class="emotion-text">{emotion}</p>
                        <p style="color: #aaaaaa;">Confidence: {confidence:.2f}%</p>
                    </div>
                """, unsafe_allow_html=True)
                
                # Success balloons
                if emotion == "Happy":
                    st.balloons()

else:
    st.info("👆 Please upload a photo to start.")

# --- FOOTER ---
st.markdown("---")
st.markdown("<p style='text-align: center; color: grey;'>AI Computer Vision Assignment - Facial Emotion Recognition</p>", unsafe_allow_html=True)

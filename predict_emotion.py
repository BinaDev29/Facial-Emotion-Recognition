import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os

# --- CONFIGURATION ---
MODEL_PATH = "emotion_model.h5"
IMG_SIZE = 48
EMOTIONS = ['Anger', 'Contempt', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprised']

def predict_emotion(image_path):
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model file '{MODEL_PATH}' not found! Please run train_emotion.py first.")
        return

    # 1. Load Model
    model = load_model(MODEL_PATH)
    
    # 2. Read and Preprocess Image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"❌ Could not read image at {image_path}")
        return
    
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_normalized = img_resized / 255.0
    img_reshaped = img_normalized.reshape(1, IMG_SIZE, IMG_SIZE, 1)
    
    # 3. Predict
    prediction = model.predict(img_reshaped)
    max_index = np.argmax(prediction[0])
    emotion = EMOTIONS[max_index]
    confidence = prediction[0][max_index] * 100
    
    print(f"\n📸 Image: {os.path.basename(image_path)}")
    print(f"🎭 Predicted Emotion: {emotion}")
    print(f"📈 Confidence: {confidence:.2f}%")
    
    # 4. Display (Optional)
    # cv2.putText(img, f"{emotion} ({confidence:.1f}%)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    # cv2.imshow("Prediction", img)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

if __name__ == "__main__":
    # Test with an image from your dataset (e.g., from folder 0)
    test_img = r"c:\Users\Hp\Downloads\Facial Emotion Recogination\images\0\Happy.jpg"
    predict_emotion(test_img)

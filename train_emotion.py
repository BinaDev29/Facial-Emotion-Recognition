import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam

# --- CONFIGURATION ---
BASE_DIR = r"c:\Users\Hp\Downloads\Facial Emotion Recogination"
IMAGE_DIR = os.path.join(BASE_DIR, "images")
IMG_SIZE = 48  # Resizing to 48x48
EMOTIONS = ['Anger', 'Contempt', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprised']
LABEL_MAP = {emotion: i for i, emotion in enumerate(EMOTIONS)}

def load_data():
    print("🚀 Starting data loading and resizing...")
    images = []
    labels = []
    
    # Iterate through each person's folder (0, 1, 2...)
    for person_id in os.listdir(IMAGE_DIR):
        person_path = os.path.join(IMAGE_DIR, person_id)
        if not os.path.isdir(person_path):
            continue
            
        # Iterate through images in the folder (Happy.jpg, Sad.jpg...)
        for img_name in os.listdir(person_path):
            # Extract emotion name (e.g., 'Happy' from 'Happy.jpg')
            emotion_name = img_name.split('.')[0]
            if emotion_name in LABEL_MAP:
                img_path = os.path.join(person_path, img_name)
                
                # 1. READ & RESIZE
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE) # Emotions are often better in Grayscale
                if img is not None:
                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                    images.append(img)
                    labels.append(LABEL_MAP[emotion_name])
                else:
                    print(f"⚠️ Could not read: {img_path}")

    images = np.array(images).reshape(-1, IMG_SIZE, IMG_SIZE, 1) # Reshape for CNN
    images = images / 255.0  # Normalize to [0, 1]
    labels = to_categorical(np.array(labels), num_classes=len(EMOTIONS))
    
    print(f"✅ Loaded {len(images)} images across {len(EMOTIONS)} classes.")
    return images, labels

def build_model():
    print("🏗️ Building CNN Model...")
    model = Sequential([
        # Block 1
        Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 1)),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.25),
        
        # Block 2
        Conv2D(64, (3,3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.25),
        
        # Block 3
        Conv2D(128, (3,3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.25),
        
        # Fully Connected
        Flatten(),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(len(EMOTIONS), activation='softmax')
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.001), 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])
    return model

if __name__ == "__main__":
    # 1. Load and Preprocess Data
    X, y = load_data()
    
    # 2. DATA SPLIT (Train: 80%, Val: 10%, Test: 10%)
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    
    print(f"📊 Split: Train({len(X_train)}), Val({len(X_val)}), Test({len(X_test)})")
    
    # 3. DATA AUGMENTATION
    datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    # 4. Build and Train
    model = build_model()
    model.summary()
    
    print("⏳ Starting Training... (This might take a few minutes)")
    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=32),
        validation_data=(X_val, y_val),
        epochs=50, # Adjust as needed
        verbose=1
    )
    
    # 5. SAVE MODEL
    model.save("emotion_model.h5")
    print("💾 Model saved as 'emotion_model.h5'")
    
    # 6. EVALUATION & VISUALIZATION
    plt.figure(figsize=(12, 4))
    
    # Plot Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    plt.title('Model Accuracy')
    plt.legend()
    
    # Plot Loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Model Loss')
    plt.legend()
    
    plt.savefig("training_results.png")
    plt.show()
    
    # Final Test Accuracy
    test_loss, test_acc = model.evaluate(X_test, y_test)
    print(f"🎯 Final Test Accuracy: {test_acc*100:.2f}%")

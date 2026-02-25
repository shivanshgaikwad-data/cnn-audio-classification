import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import cv2
from tensorflow.keras.models import load_model

# ================= CONFIG =================
MODEL_PATH = "audio_spectrogram_cnn.h5"
AUDIO_PATH = "test_audio/random_test.wav"

IMG_HEIGHT = 128
IMG_WIDTH = 128
DURATION = 10
SR = 22050

# Example shown below — CHANGE if your order differs
CLASS_NAMES = ["R_dominica", "S_oryzae", "T_castaneum"]
# ==========================================

# Load trained model
model = load_model(MODEL_PATH)

# -------- AUDIO → MEL SPECTROGRAM --------
y, sr = librosa.load(
    AUDIO_PATH,
    sr=SR,
    mono=True,
    duration=DURATION
)

mel = librosa.feature.melspectrogram(
    y=y,
    sr=sr,
    n_mels=128,
    fmax=8000
)

mel_db = librosa.power_to_db(mel, ref=np.max)

# -------- PROPER RESIZE (CRITICAL FIX) --------
mel_db_resized = cv2.resize(
    mel_db,
    (IMG_WIDTH, IMG_HEIGHT),
    interpolation=cv2.INTER_LINEAR
)

# Normalize (same logic as training)
mel_db_resized = (mel_db_resized - mel_db_resized.min()) / (
    mel_db_resized.max() - mel_db_resized.min()
)

# Convert to 3-channel image
image = np.stack([mel_db_resized]*3, axis=-1)
image = np.expand_dims(image, axis=0)

# -------- PREDICTION --------
predictions = model.predict(image)[0]

predicted_index = np.argmax(predictions)
predicted_class = CLASS_NAMES[predicted_index]
confidence = predictions[predicted_index] * 100

# -------- OUTPUT --------
print("\n🎯 PREDICTION RESULT")
print("-------------------")
print(f"Predicted Insect : {predicted_class}")
print(f"Confidence       : {confidence:.2f}%")
print("\nClass Probabilities:")
for name, prob in zip(CLASS_NAMES, predictions):
    print(f"{name:15s}: {prob*100:.2f}%")

# -------- DISPLAY SPECTROGRAM --------
plt.figure(figsize=(6, 4))
librosa.display.specshow(mel_db, sr=sr, x_axis="time", y_axis="mel")
plt.title(f"Predicted: {predicted_class} ({confidence:.1f}%)")
plt.colorbar(format="%+2.0f dB")
plt.tight_layout()
plt.show()

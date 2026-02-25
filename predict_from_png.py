import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

MODEL_PATH = "audio_spectrogram_cnn.h5"
IMAGE_PATH = "test_audio/test_spec.png"

CLASS_NAMES = ["R_dominica", "S_oryzae", "T_castaneum"]
IMG_SIZE = (128, 128)

model = load_model(MODEL_PATH)

img = load_img(IMAGE_PATH, target_size=IMG_SIZE)
img_array = img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

preds = model.predict(img_array)[0]

print("\n🎯 Prediction:")
for name, p in zip(CLASS_NAMES, preds):
    print(f"{name:15s}: {p*100:.2f}%")

print(f"\nPredicted class: {CLASS_NAMES[np.argmax(preds)]}")

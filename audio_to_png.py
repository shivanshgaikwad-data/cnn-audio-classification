import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import os

AUDIO_PATH = "test_audio/random_test.wav"
OUTPUT_IMAGE = "test_audio/test_spec.png"

y, sr = librosa.load(AUDIO_PATH, sr=22050, mono=True, duration=10)

mel = librosa.feature.melspectrogram(
    y=y,
    sr=sr,
    n_mels=128,
    fmax=8000
)

mel_db = librosa.power_to_db(mel, ref=np.max)

plt.figure(figsize=(3, 3))
librosa.display.specshow(mel_db, sr=sr)
plt.axis("off")
plt.tight_layout(pad=0)
plt.savefig(OUTPUT_IMAGE, bbox_inches="tight", pad_inches=0)
plt.close()

print("✅ Spectrogram saved as PNG")

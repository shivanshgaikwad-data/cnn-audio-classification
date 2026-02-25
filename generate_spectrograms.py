import os
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# ================= CONFIG =================
INPUT_DIR = "audio_data"
OUTPUT_DIR = "spectrograms"
CLASSES = ["R_dominica", "S_oryzae", "T_castaneum"]
DURATION = 10          # seconds
N_MELS = 128
FMAX = 8000
# ==========================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

def save_mel_spectrogram(audio_path, save_path):
    y, sr = librosa.load(audio_path, duration=DURATION)

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=N_MELS,
        fmax=FMAX
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)

    plt.figure(figsize=(3, 3))
    librosa.display.specshow(mel_db, sr=sr)
    plt.axis("off")
    plt.tight_layout(pad=0)

    plt.savefig(save_path, bbox_inches="tight", pad_inches=0)
    plt.close("all")


for label in CLASSES:
    input_folder = os.path.join(INPUT_DIR, label)
    output_folder = os.path.join(OUTPUT_DIR, label)

    os.makedirs(output_folder, exist_ok=True)

    files = [f for f in os.listdir(input_folder) if f.endswith(".wav")]

    for file in tqdm(files, desc=f"Processing {label}"):
        audio_path = os.path.join(input_folder, file)
        image_name = file.replace(".wav", ".png")
        save_path = os.path.join(output_folder, image_name)

        save_mel_spectrogram(audio_path, save_path)

print("✅ ALL spectrograms generated successfully!")

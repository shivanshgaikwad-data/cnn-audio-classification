import os
import librosa
import soundfile as sf

UPLOAD_DIR = "upload_audio"
OUTPUT_DIR = "new_data"

WINDOW_LENGTH = 10   # seconds
OVERLAP = 5          # seconds
SAMPLE_RATE = 22050


def get_single_wav_file(folder):
    wav_files = [f for f in os.listdir(folder) if f.lower().endswith(".wav")]

    if len(wav_files) == 0:
        raise FileNotFoundError("No .wav file found in upload_audio/")
    if len(wav_files) > 1:
        raise RuntimeError("More than one .wav file found. Please upload ONLY ONE file.")

    return wav_files[0]


def split_audio_with_overlap(input_wav_path, output_folder):
    audio, sr = librosa.load(input_wav_path, sr=SAMPLE_RATE)

    window_samples = int(WINDOW_LENGTH * sr)
    overlap_samples = int(OVERLAP * sr)
    step = window_samples - overlap_samples

    if step <= 0:
        raise ValueError("Overlap must be smaller than window length")

    segment_count = 0

    for start in range(0, len(audio) - window_samples + 1, step):
        end = start + window_samples
        segment = audio[start:end]

        out_path = os.path.join(
            output_folder,
            f"segment_{segment_count:04d}.wav"
        )

        sf.write(out_path, segment, sr)
        segment_count += 1

    print(f"Created {segment_count} segments.")


def main():
    if not os.path.exists(UPLOAD_DIR):
        raise FileNotFoundError("upload_audio folder does not exist")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    wav_file = get_single_wav_file(UPLOAD_DIR)
    audio_name = os.path.splitext(wav_file)[0]

    input_path = os.path.join(UPLOAD_DIR, wav_file)
    output_path = os.path.join(OUTPUT_DIR, audio_name)

    os.makedirs(output_path, exist_ok=True)

    print(f"Processing: {wav_file}")
    split_audio_with_overlap(input_path, output_path)
    print("Done.")


if __name__ == "__main__":
    main()

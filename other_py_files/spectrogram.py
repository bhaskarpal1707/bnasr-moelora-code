
import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# ==============================
# Input and output paths
# ==============================

audio_path = "/home/ujjwal/omni/final_total_audio_dataset/test/audio_4_0.08_5.80.wav"

output_dir = "/home/ujjwal/bnasr-moelora/other_py_files"

os.makedirs(output_dir, exist_ok=True)

# Output filenames
base_name = os.path.splitext(os.path.basename(audio_path))[0]

png_path = os.path.join(output_dir, base_name + "_spectrogram.png")
jpg_path = os.path.join(output_dir, base_name + "_spectrogram.jpg")


# ==============================
# Load WAV audio
# ==============================

y, sr = librosa.load(audio_path, sr=None, mono=True)

print("Audio loaded successfully")
print("Sample rate:", sr)
print("Duration:", librosa.get_duration(y=y, sr=sr), "seconds")


# ==============================
# Generate Spectrogram
# ==============================

# STFT parameters
n_fft = 2048
hop_length = 512

# Short-Time Fourier Transform
D = librosa.stft(
    y,
    n_fft=n_fft,
    hop_length=hop_length
)

# Convert amplitude to decibels
S_db = librosa.amplitude_to_db(
    np.abs(D),
    ref=np.max
)


# ==============================
# Plot Spectrogram
# ==============================

plt.figure(figsize=(12, 5))

librosa.display.specshow(
    S_db,
    sr=sr,
    hop_length=hop_length,
    x_axis="time",
    y_axis="hz",
    cmap="magma"
)

plt.colorbar(format="%+2.0f dB", label="Amplitude (dB)")

plt.title("Audio Spectrogram")
plt.xlabel("Time (seconds)")
plt.ylabel("Frequency (Hz)")

plt.tight_layout()


# ==============================
# Save PNG and JPG
# ==============================

plt.savefig(
    png_path,
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(
    jpg_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nSpectrogram saved successfully!")
print("PNG:", png_path)
print("JPG:", jpg_path)


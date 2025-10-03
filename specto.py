import os
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

# -----------------------------
# Konfigurasi
# -----------------------------
input_root = 'dataset'        # folder utama dataset
output_root = 'spectrograms'  # folder untuk menyimpan hasil spektrogram
os.makedirs(output_root, exist_ok=True)

# -----------------------------
# Fungsi konversi
# -----------------------------
def wav_to_spectrogram(wav_path, output_path):
    y, sr = librosa.load(wav_path, sr=None)
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_dB = librosa.power_to_db(S, ref=np.max)

    plt.figure(figsize=(3,3))
    librosa.display.specshow(S_dB, sr=sr, x_axis='time', y_axis='mel')
    plt.axis('off')
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
    plt.close()

# -----------------------------
# Loop semua kelas dan file
# -----------------------------
for class_name in os.listdir(input_root):
    class_input_folder = os.path.join(input_root, class_name)
    if os.path.isdir(class_input_folder):
        class_output_folder = os.path.join(output_root, class_name)
        os.makedirs(class_output_folder, exist_ok=True)

        for filename in os.listdir(class_input_folder):
            if filename.endswith('.wav'):
                wav_path = os.path.join(class_input_folder, filename)
                output_path = os.path.join(class_output_folder, filename.replace('.wav', '.png'))
                wav_to_spectrogram(wav_path, output_path)
                print(f'Converted {filename} → {class_name}/')

print("Selesai mengubah semua file .wav menjadi spektrogram!")

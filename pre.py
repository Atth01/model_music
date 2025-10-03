import os
import librosa
import numpy as np
from sklearn.model_selection import train_test_split

# ==== Parameter Preprocessing ====
SR = 22050          # sample rate
DURATION = 3.0      # durasi tiap audio (detik)
SAMPLES = int(SR * DURATION)
N_MELS = 128        # jumlah mel bands
N_FFT = 2048        # ukuran window FFT
HOP_LENGTH = 512    # langkah antar frame

# ==== Fungsi preprocessing untuk 1 file ====
def preprocess_audio(path):
    # 1. Load audio
    y, _ = librosa.load(path, sr=SR, mono=True)
    
    # 2. Pad/trim supaya pas durasi
    if len(y) < SAMPLES:
        y = np.pad(y, (0, SAMPLES - len(y)))
    else:
        y = y[:SAMPLES]

    # 3. Ubah ke Mel-Spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=SR, n_mels=N_MELS,
        n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    
    # 4. Ubah ke skala log (dB)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    # 5. Normalisasi 0–1
    mel_spec_norm = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-6)
    
    # 6. Tambah channel (biar cocok untuk Conv2D)
    mel_spec_norm = np.expand_dims(mel_spec_norm, axis=-1)  # (n_mels, time_frames, 1)
    
    return mel_spec_norm

# ==== Build dataset dari folder ====
def build_dataset(root_dir="dataset"):
    X, y = [], []
    # ganti sesuai nama folder
    labels = {"alto_wav": 0, "sopran_wav": 1}  

    for label_name, label_idx in labels.items():
        folder = os.path.join(root_dir, label_name)
        for fname in os.listdir(folder):
            if fname.lower().endswith(('.wav', '.mp3')):
                fpath = os.path.join(folder, fname)
                spec = preprocess_audio(fpath)
                X.append(spec)
                y.append(label_idx)
    
    return np.array(X), np.array(y)

# ==== Main ====
X, y = build_dataset("dataset")

print("Dataset shape:", X.shape)   # (jumlah_sample, n_mels, time_frames, 1)
print("Labels shape:", y.shape)
print("Contoh label unik:", np.unique(y))

# ==== Split train/val/test ====
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)

print("Train:", X_train.shape, y_train.shape)
print("Val  :", X_val.shape, y_val.shape)
print("Test :", X_test.shape, y_test.shape)

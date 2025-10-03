import os
import librosa
import soundfile as sf
import numpy as np

# Folder input dan output
folders = {
    'alto': 'dataset/alto_wav',
    'sopran': 'dataset/sopran_wav'
}

output_base = 'dataset_augmented'

# Membuat folder output
for label in folders:
    os.makedirs(os.path.join(output_base, label), exist_ok=True)

# Fungsi augmentasi
def augment_audio(y, sr):
    augmented = []
    
    # 1. Pitch shifting (naik/turun 2 semitone)
    for n_steps in [-2, 2]:
        y_pitch = librosa.effects.pitch_shift(y=y, sr=sr, n_steps=n_steps)
        augmented.append(y_pitch)
    
    # 2. Time stretching (0.9x dan 1.1x)
    for rate in [0.9, 1.1]:
        y_stretch = librosa.effects.time_stretch(y=y, rate=rate)
        # Time stretch bisa mengubah panjang, jadi kita potong/isi agar sama panjang
        if len(y_stretch) > len(y):
            y_stretch = y_stretch[:len(y)]
        else:
            y_stretch = np.pad(y_stretch, (0, len(y) - len(y_stretch)))
        augmented.append(y_stretch)
    
    # 3. Menambahkan noise ringan
    noise = np.random.normal(0, 0.005, len(y))
    y_noise = y + noise
    augmented.append(y_noise)
    
    # 4. Volume shift (±10%)
    y_vol_up = y * 1.1
    y_vol_down = y * 0.9
    augmented.append(y_vol_up)
    augmented.append(y_vol_down)
    
    return augmented

# Proses augmentasi
for label, folder in folders.items():
    for filename in os.listdir(folder):
        if filename.lower().endswith('.wav'):
            file_path = os.path.join(folder, filename)
            y, sr = librosa.load(path=file_path, sr=None)
            
            # Simpan file asli ke folder output
            sf.write(file=os.path.join(output_base, label, filename), data=y, samplerate=sr)
            
            # Buat augmentasi
            augmented_audios = augment_audio(y, sr)
            for i, y_aug in enumerate(augmented_audios):
                out_file = os.path.join(output_base, label, f"{os.path.splitext(filename)[0]}_aug{i+1}.wav")
                sf.write(file=out_file, data=y_aug, samplerate=sr)

print("Selesai augmentasi!")

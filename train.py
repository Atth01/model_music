# ====== 1. Import library ======
import os
import librosa
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ====== 2. Preprocessing audio ======
SR = 22050
DURATION = 3.0
SAMPLES = int(SR * DURATION)
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512

def preprocess_audio(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    if len(y) < SAMPLES:
        y = np.pad(y, (0, SAMPLES - len(y)))
    else:
        y = y[:SAMPLES]
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=SR, n_mels=N_MELS, 
        n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    mel_spec_norm = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-6)
    return np.expand_dims(mel_spec_norm, axis=-1)

def build_dataset(root_dir="spectrograms"):
    X, y = [], []
    labels = {"alto_wav": 0, "sopran_wav": 1}  # ganti sesuai folder dataset kamu
    for label_name, label_idx in labels.items():
        folder = os.path.join(root_dir, label_name)
        for fname in os.listdir(folder):
            if fname.lower().endswith(('.wav', '.mp3')):
                spec = preprocess_audio(os.path.join(folder, fname))
                X.append(spec)
                y.append(label_idx)
    return np.array(X), np.array(y)

# ====== 3. Load dataset ======
X, y = build_dataset("dataset")
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

print("Train:", X_train.shape, y_train.shape)
print("Val  :", X_val.shape, y_val.shape)
print("Test :", X_test.shape, y_test.shape)

# ====== 4. Sesuaikan input untuk MobileNetV2 (3 channel, 224x224) ======
def preprocess_data(X):
    X_resized = tf.image.resize(X, (224,224))
    X_rgb = tf.image.grayscale_to_rgb(X_resized)
    return X_rgb

X_train_rgb = preprocess_input(preprocess_data(X_train))
X_val_rgb   = preprocess_input(preprocess_data(X_val))
X_test_rgb  = preprocess_input(preprocess_data(X_test))

# ====== 5. Bangun model MobileNetV2 ======
base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224,224,3))
base_model.trainable = False  # freeze layer awal

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(2, activation="softmax")  # 2 kelas: Alto dan Sopran
])

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

# ====== 6. Training ======
history = model.fit(
    X_train_rgb, y_train,
    validation_data=(X_val_rgb, y_val),
    epochs=10,
    batch_size=16
)

# ====== 7. Evaluasi dan Confusion Matrix ======
y_pred = np.argmax(model.predict(X_test_rgb), axis=1)
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Alto","Sopran"])
disp.plot(cmap="Blues")
plt.show()

# ====== 8. Grafik Loss & Akurasi ======
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.legend()
plt.title("Loss Curve")

plt.subplot(1,2,2)
plt.plot(history.history["accuracy"], label="Train Acc")
plt.plot(history.history["val_accuracy"], label="Val Acc")
plt.legend()
plt.title("Accuracy Curve")

plt.show()

# ====== 9. Simpan model ke file .h5 ======
model.save("model_suara.h5")
print("✅ Model berhasil disimpan ke model_alto_sopran.h5")
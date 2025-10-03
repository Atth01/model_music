# ====== 1. Import library ======
import os
import librosa
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ====== 2. Preprocessing audio ======
SR = 22050
DURATION = 3.0
SAMPLES = int(SR * DURATION)
N_MFCC = 40
MAX_PAD_LEN = 174

def extract_mfcc(file_path, n_mfcc=N_MFCC, max_pad_len=MAX_PAD_LEN):
    y, sr = librosa.load(file_path, sr=SR)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    if mfcc.shape[1] < max_pad_len:
        pad_width = max_pad_len - mfcc.shape[1]
        mfcc = np.pad(mfcc, pad_width=((0,0),(0,pad_width)), mode='constant')
    else:
        mfcc = mfcc[:, :max_pad_len]
    return mfcc.T  # transpose supaya shape = (time_steps, n_mfcc)

def build_dataset(root_dir="dataset"):
    X, y = [], []
    labels = {"alto_wav": 0, "sopran_wav": 1}
    for label_name, label_idx in labels.items():
        folder = os.path.join(root_dir, label_name)
        for fname in os.listdir(folder):
            if fname.lower().endswith(('.wav', '.mp3')):
                mfcc = extract_mfcc(os.path.join(folder, fname))
                X.append(mfcc)
                y.append(label_idx)
    return np.array(X), np.array(y)

# ====== 3. Load dataset ======
X, y = build_dataset("dataset")
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

print("Train:", X_train.shape, y_train.shape)
print("Val  :", X_val.shape, y_val.shape)
print("Test :", X_test.shape, y_test.shape)

# ====== 4. Bangun model CNN + LSTM ======
input_shape = (MAX_PAD_LEN, N_MFCC)
model = models.Sequential([
    layers.Conv1D(64, 3, activation='relu', input_shape=input_shape),
    layers.BatchNormalization(),
    layers.MaxPooling1D(2),
    layers.Conv1D(128, 3, activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling1D(2),
    layers.LSTM(64, return_sequences=False),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(2, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

# ====== 5. Training ======
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=16
)

# ====== 6. Evaluasi ======
y_pred = np.argmax(model.predict(X_test), axis=1)
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Alto","Sopran"])
disp.plot(cmap="Blues")
plt.show()

# ====== 7. Grafik Loss & Akurasi ======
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

# ====== 8. Simpan model ======
model.save("model_deteksi.h5")
print("✅ Model berhasil disimpan ke model_deteksi.h5")

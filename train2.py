import os
import librosa
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# ====== 1. Preprocessing audio ======
SR = 22050
DURATION = 3.0
N_MFCC = 40
MAX_PAD_LEN = 174
IMG_SIZE = 224

def extract_mfcc_image(file_path, n_mfcc=N_MFCC, max_pad_len=MAX_PAD_LEN):
    y, sr = librosa.load(file_path, sr=SR)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    
    if mfcc.shape[1] < max_pad_len:
        pad_width = max_pad_len - mfcc.shape[1]
        mfcc = np.pad(mfcc, pad_width=((0,0),(0,pad_width)), mode='constant')
    else:
        mfcc = mfcc[:, :max_pad_len]
    
    mfcc = np.expand_dims(mfcc, axis=-1)
    mfcc = tf.image.resize(mfcc, (IMG_SIZE, IMG_SIZE))
    mfcc = tf.image.grayscale_to_rgb(mfcc)
    return mfcc.numpy()

def build_dataset(root_dir="dataset_augmented"):
    X, y = [], []
    labels = {"alto":0, "sopran":1}
    for label_name, label_idx in labels.items():
        folder = os.path.join(root_dir, label_name)
        for fname in os.listdir(folder):
            if fname.lower().endswith(('.wav','.mp3')):
                mfcc_img = extract_mfcc_image(os.path.join(folder, fname))
                X.append(mfcc_img)
                y.append(label_idx)
    return np.array(X), np.array(y)

# ====== 2. Load dataset ======
X, y = build_dataset("dataset_augmented")
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

# Normalisasi
X_train = X_train / 255.0
X_val   = X_val / 255.0
X_test  = X_test / 255.0

# ====== 3. Bangun model ResNet50 ======
base_model = ResNet50(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(2, activation="softmax")
])

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

# ====== 4. Training ======
from sklearn.utils.class_weight import compute_class_weight
class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_train), y=y_train)
class_weights_dict = dict(enumerate(class_weights))

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=15,
    batch_size=16,
    class_weight=class_weights_dict
)

# ====== 5. Evaluasi ======
y_pred = np.argmax(model.predict(X_test), axis=1)
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Alto","Sopran"])
disp.plot(cmap="Blues")
plt.show()

# ====== 6. Grafik Loss & Akurasi ======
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

# ====== 7. Simpan model ======
model.save("model_resnet50_audio_new.h5")
print("✅ Model ResNet50 berhasil disimpan!")

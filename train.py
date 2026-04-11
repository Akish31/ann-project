import os
import numpy as np
import librosa
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
import tensorflow as tf

DATASET_PATH = "dataset"

commands = ["cat","bird","forward","marvin","house","wow"]

X = []
y = []

print("Loading dataset...")

for command in commands:
    
    folder = os.path.join(DATASET_PATH, command)

    for file in tqdm(os.listdir(folder)):

        file_path = os.path.join(folder, file)

        audio, sr = librosa.load(file_path, sr=16000)

        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)

        mfcc_mean = np.mean(mfcc.T, axis=0)

        X.append(mfcc_mean)
        y.append(command)

X = np.array(X)
y = np.array(y)

print("Dataset shape:", X.shape)

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

y_categorical = to_categorical(y_encoded)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_categorical, test_size=0.2, random_state=42
)

model = tf.keras.Sequential([
    
    tf.keras.layers.Dense(64, activation='relu', input_shape=(13,)),
    
    tf.keras.layers.Dense(32, activation='relu'),
    
    tf.keras.layers.Dense(len(commands), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

history = model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=32,
    validation_data=(X_test, y_test)
)

model.save("voice_command_model.h5")
print("Model saved successfully!")


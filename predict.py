import numpy as np
import librosa
import tensorflow as tf

commands = ["bird","marvin","cat","forward","house","wow"]

model = tf.keras.models.load_model("voice_command_model.h5")

audio_file = "test.wav"

audio, sr = librosa.load(audio_file, sr=16000)

mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)

mfcc_mean = np.mean(mfcc.T, axis=0)

mfcc_mean = mfcc_mean.reshape(1,-1)

prediction = model.predict(mfcc_mean)

command = commands[np.argmax(prediction)]

print("Predicted command:", command)

# Voice Command Recognition Model

An artificial neural network (ANN) model for recognizing voice commands.

## Commands Recognized
- cat, dog, eight, nine, off, on

## Files
- `train.py` - Script to train the model on the dataset
- `predict.py` - Script to make predictions on audio files
- `voice_command_model.h5` - Trained model (download from releases)
- `dataset/` - Training dataset folder with command subfolders

## Installation
```bash
pip install -r requirements.txt
```

## Training
```bash
python train.py
```

## Prediction
Update the audio file path in `predict.py` and run:
```bash
python predict.py
```

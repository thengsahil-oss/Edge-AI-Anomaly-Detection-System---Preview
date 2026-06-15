import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
LOGS_DIR = os.path.join(BASE_DIR, 'logs')

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

SAMPLING_RATE = 250
SEQUENCE_LENGTH = 100
THRESHOLD = 0.05

ECG_BASE_FREQUENCY = 1.2
ECG_AMPLITUDE = 1.0
NOISE_LEVEL = 0.1

LSTM_UNITS = 64
EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 0.001

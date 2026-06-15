import numpy as np
from typing import Tuple
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import config

try:
    from tensorflow.keras.models import Model, load_model
    from tensorflow.keras.layers import Input, LSTM, RepeatVector, TimeDistributed, Dense
    from tensorflow.keras.optimizers import Adam
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False


class StatisticalAnomalyDetector:
    """
    Lightweight fallback anomaly detector using rolling statistics (Z-score)
    Works without TensorFlow!
    """
    def __init__(self, sequence_length: int = config.SEQUENCE_LENGTH):
        self.sequence_length = sequence_length
        self.threshold = 4.0
        self.mean = 0.0
        self.std = 1.0
        
    def fit(self, X_train: np.ndarray):
        data_flat = X_train.flatten()
        self.mean = np.mean(data_flat)
        self.std = np.std(data_flat)
        self.threshold = 4.0
        
    def detect_anomaly(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        data_flat = X.flatten()
        z_scores = np.abs((data_flat - self.mean) / (self.std + 1e-8))
        max_z = np.max(z_scores)
        mse = np.array([max_z ** 2])
        anomalies = np.array([max_z > self.threshold])
        return anomalies, mse
        
    def save_model(self, path: str):
        stats_path = os.path.splitext(path)[0] + '_stats.npz'
        np.savez(stats_path, mean=self.mean, std=self.std, threshold=self.threshold)
        
    def load_model(self, path: str):
        stats_path = os.path.splitext(path)[0] + '_stats.npz'
        if os.path.exists(stats_path):
            data = np.load(stats_path)
            self.mean = data['mean']
            self.std = data['std']
            self.threshold = data['threshold']


class LSTMAnomalyDetector:
    def __init__(self, sequence_length: int = config.SEQUENCE_LENGTH, lstm_units: int = config.LSTM_UNITS):
        self.sequence_length = sequence_length
        self.lstm_units = lstm_units
        self.model = None
        self.threshold = config.THRESHOLD
        self.use_statistical = not TENSORFLOW_AVAILABLE
        
        if self.use_statistical:
            print("INFO: TensorFlow not found, using Statistical Anomaly Detector fallback!")
            self.stat_detector = StatisticalAnomalyDetector(sequence_length)
        
    def build_model(self):
        if not TENSORFLOW_AVAILABLE:
            return
        inputs = Input(shape=(self.sequence_length, 1))
        
        encoder = LSTM(self.lstm_units, activation='relu', return_sequences=False)(inputs)
        encoder = RepeatVector(self.sequence_length)(encoder)
        
        decoder = LSTM(self.lstm_units, activation='relu', return_sequences=True)(encoder)
        outputs = TimeDistributed(Dense(1))(decoder)
        
        self.model = Model(inputs=inputs, outputs=outputs)
        self.model.compile(optimizer=Adam(learning_rate=config.LEARNING_RATE), loss='mse')
        
    def train(self, X_train: np.ndarray, epochs: int = config.EPOCHS, batch_size: int = config.BATCH_SIZE):
        if self.use_statistical:
            print("INFO: Training Statistical Anomaly Detector...")
            self.stat_detector.fit(X_train)
            self.threshold = self.stat_detector.threshold
            class MockHistory:
                history = {'loss': [0.1], 'val_loss': [0.1]}
            return MockHistory()
            
        if self.model is None:
            self.build_model()
            
        history = self.model.fit(
            X_train, X_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.1,
            shuffle=True
        )
        
        X_train_pred = self.model.predict(X_train)
        train_mse = np.mean(np.power(X_train - X_train_pred, 2), axis=(1, 2))
        self.threshold = np.mean(train_mse) + np.std(train_mse)
        
        return history
        
    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.use_statistical:
            return X
        return self.model.predict(X)
        
    def detect_anomaly(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.use_statistical:
            return self.stat_detector.detect_anomaly(X)
            
        X_pred = self.predict(X)
        mse = np.mean(np.power(X - X_pred, 2), axis=(1, 2))
        anomalies = mse > self.threshold
        return anomalies, mse
        
    def save_model(self, path: str):
        if self.use_statistical:
            self.stat_detector.save_model(path)
        else:
            self.model.save(path)
            threshold_path = os.path.splitext(path)[0] + '_threshold.npy'
            np.save(threshold_path, self.threshold)
        
    def load_model(self, path: str):
        stats_path = os.path.splitext(path)[0] + '_stats.npz'
        if os.path.exists(stats_path):
            self.use_statistical = True
            self.stat_detector = StatisticalAnomalyDetector(self.sequence_length)
            self.stat_detector.load_model(path)
            self.threshold = self.stat_detector.threshold
        elif TENSORFLOW_AVAILABLE:
            self.model = load_model(path)
            threshold_path = os.path.splitext(path)[0] + '_threshold.npy'
            if os.path.exists(threshold_path):
                self.threshold = np.load(threshold_path)


if __name__ == "__main__":
    detector = LSTMAnomalyDetector()
    if TENSORFLOW_AVAILABLE:
        detector.build_model()
        detector.model.summary()
    else:
        print("Statistical detector ready!")

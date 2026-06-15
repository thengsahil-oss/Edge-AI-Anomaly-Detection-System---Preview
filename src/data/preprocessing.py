import numpy as np
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import config


class TimeSeriesPreprocessor:
    def __init__(self, sequence_length: int = config.SEQUENCE_LENGTH):
        self.sequence_length = sequence_length
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        
    def fit(self, data: np.ndarray):
        self.scaler.fit(data.reshape(-1, 1))
        
    def transform(self, data: np.ndarray) -> np.ndarray:
        scaled = self.scaler.transform(data.reshape(-1, 1)).flatten()
        return scaled
        
    def create_sequences(self, data: np.ndarray) -> np.ndarray:
        sequences = []
        for i in range(len(data) - self.sequence_length):
            sequences.append(data[i:i + self.sequence_length])
        return np.array(sequences).reshape(-1, self.sequence_length, 1)
        
    def fit_transform(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        self.fit(data)
        scaled = self.transform(data)
        sequences = self.create_sequences(scaled)
        return scaled, sequences


if __name__ == "__main__":
    from simulator import TimeSeriesSimulator
    
    simulator = TimeSeriesSimulator()
    t, ecg_data = simulator.generate_ecg_signal(duration=60, anomaly=False)
    
    preprocessor = TimeSeriesPreprocessor()
    scaled_data, sequences = preprocessor.fit_transform(ecg_data)
    
    print(f"Original data shape: {ecg_data.shape}")
    print(f"Scaled data shape: {scaled_data.shape}")
    print(f"Sequences shape: {sequences.shape}")

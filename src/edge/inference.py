import numpy as np
from collections import deque
import os
import joblib
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.anomaly_detector import LSTMAnomalyDetector
import config


class EdgeInferenceEngine:
    def __init__(self, model_path: str, scaler_path: str):
        self.detector = LSTMAnomalyDetector()
        self.detector.load_model(model_path)
        
        self.scaler = joblib.load(scaler_path)
        
        self.sequence_length = config.SEQUENCE_LENGTH
        self.data_buffer = deque(maxlen=self.sequence_length)
        
    def process_data_point(self, data_point: float) -> dict:
        self.data_buffer.append(data_point)
        
        result = {
            'data_point': data_point,
            'is_anomaly': False,
            'mse': 0.0,
            'ready': False
        }
        
        if len(self.data_buffer) == self.sequence_length:
            data_array = np.array(self.data_buffer).reshape(-1, 1)
            scaled = self.scaler.transform(data_array).flatten()
            sequence = scaled.reshape(1, self.sequence_length, 1)
            
            anomalies, mse = self.detector.detect_anomaly(sequence)
            
            result['is_anomaly'] = bool(anomalies[0])
            result['mse'] = float(mse[0])
            result['ready'] = True
            
        return result


if __name__ == "__main__":
    from src.data.simulator import TimeSeriesSimulator
    
    model_path = os.path.join(config.MODELS_DIR, 'lstm_anomaly_detector.h5')
    scaler_path = os.path.join(config.MODELS_DIR, 'scaler.joblib')
    
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        engine = EdgeInferenceEngine(model_path, scaler_path)
        simulator = TimeSeriesSimulator()
        
        t, test_data = simulator.generate_ecg_signal(duration=10, anomaly=True)
        
        print("Testing edge inference...")
        anomaly_count = 0
        for i, dp in enumerate(test_data):
            res = engine.process_data_point(dp)
            if res['ready'] and res['is_anomaly']:
                anomaly_count += 1
                print(f"Anomaly detected at index {i}, MSE: {res['mse']:.4f}")
                
        print(f"Total anomalies detected: {anomaly_count}")
    else:
        print("Model or scaler not found. Please train the model first!")

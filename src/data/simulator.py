import numpy as np
from typing import Tuple
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import config


class TimeSeriesSimulator:
    def __init__(self, sampling_rate: int = config.SAMPLING_RATE):
        self.sampling_rate = sampling_rate
        
    def generate_ecg_signal(self, duration: float, anomaly: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        t = np.linspace(0, duration, int(self.sampling_rate * duration))
        base_freq = config.ECG_BASE_FREQUENCY
        period = 1 / base_freq
        
        # Generate ECG components
        phase = t % period
        p_wave = 0.1 * np.sin(2 * np.pi * 5 * base_freq * t) * np.exp(-((phase - 0.1) ** 2) / 0.002)
        qrs_complex = config.ECG_AMPLITUDE * np.exp(-((phase - 0.2) ** 2) / 0.001)
        t_wave = 0.3 * np.sin(2 * np.pi * 2 * base_freq * t) * np.exp(-((phase - 0.4) ** 2) / 0.008)
        
        ecg = p_wave + qrs_complex + t_wave
        ecg += config.NOISE_LEVEL * np.random.randn(len(ecg))
        
        if anomaly:
            # Make anomaly in a smaller, more distinct section
            anomaly_start = int(0.6 * len(ecg))
            anomaly_end = int(0.65 * len(ecg))
            # EXTREMELY LARGE, obvious anomaly
            ecg[anomaly_start:anomaly_end] += 20.0 * np.ones(anomaly_end - anomaly_start) + 5.0 * np.random.randn(anomaly_end - anomaly_start)
        
        return t, ecg
    
    def generate_industrial_sensor(self, duration: float, anomaly: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        t = np.linspace(0, duration, int(self.sampling_rate * duration))
        
        normal_signal = 0.5 * np.sin(2 * np.pi * 2 * t) + 0.3 * np.sin(2 * np.pi * 5 * t)
        normal_signal += config.NOISE_LEVEL * np.random.randn(len(normal_signal))
        
        if anomaly:
            anomaly_start = int(0.3 * len(normal_signal))
            anomaly_end = int(0.5 * len(normal_signal))
            normal_signal[anomaly_start:anomaly_end] += 1.5 * np.random.randn(anomaly_end - anomaly_start)
        
        return t, normal_signal


if __name__ == "__main__":
    simulator = TimeSeriesSimulator()
    
    t_ecg, ecg_normal = simulator.generate_ecg_signal(duration=10, anomaly=False)
    t_ecg_anomaly, ecg_anomaly = simulator.generate_ecg_signal(duration=10, anomaly=True)
    
    t_industrial, industrial_normal = simulator.generate_industrial_sensor(duration=10, anomaly=False)
    t_industrial_anomaly, industrial_anomaly = simulator.generate_industrial_sensor(duration=10, anomaly=True)
    
    np.save(os.path.join(config.DATA_DIR, 'ecg_normal.npy'), ecg_normal)
    np.save(os.path.join(config.DATA_DIR, 'ecg_anomaly.npy'), ecg_anomaly)
    np.save(os.path.join(config.DATA_DIR, 'industrial_normal.npy'), industrial_normal)
    np.save(os.path.join(config.DATA_DIR, 'industrial_anomaly.npy'), industrial_anomaly)
    
    print("Simulated data generated successfully!")

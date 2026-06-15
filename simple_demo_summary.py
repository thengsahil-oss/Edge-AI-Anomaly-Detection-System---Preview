import os
import sys
import numpy as np

sys.path.append(os.path.abspath('.'))
from src.data.simulator import TimeSeriesSimulator
from src.edge.inference import EdgeInferenceEngine
import config

def main():
    print("="*80)
    print(" " * 20 + "EDGE AI ANOMALY DETECTION SYSTEM - DEMO")
    print("="*80)
    
    model_path = os.path.join(config.MODELS_DIR, 'lstm_anomaly_detector.h5')
    scaler_path = os.path.join(config.MODELS_DIR, 'scaler.joblib')
    
    print("\n1. Loading model...")
    engine = EdgeInferenceEngine(model_path, scaler_path)
    print("   [OK] Model loaded!")
    
    print("\n2. Generating test data...")
    simulator = TimeSeriesSimulator()
    t_normal, data_normal = simulator.generate_ecg_signal(duration=25, anomaly=False)
    t_anomaly, data_anomaly = simulator.generate_ecg_signal(duration=5, anomaly=True)
    
    t_total = np.concatenate([t_normal, t_anomaly + 25])
    data_total = np.concatenate([data_normal, data_anomaly])
    
    true_anomaly_start = len(data_normal)
    true_anomaly_end = len(data_total)
    print("   [OK] Test data generated!")
    print(f"   - Duration: 30 seconds")
    print(f"   - Total points: {len(data_total)}")
    
    print("\n3. Detecting anomalies...")
    detected = []
    for dp in data_total:
        res = engine.process_data_point(dp)
        if res['ready']:
            detected.append(res['is_anomaly'])
        else:
            detected.append(False)
    
    print("   [OK] Detection complete!")
    detected_count = sum(detected)
    print(f"   - Detected anomalies: {detected_count}")
    
    print("\n" + "="*80)
    print(" " * 20 + "DEMO COMPLETE!")
    print("="*80)
    print("\nTo see the plot, open 'logs/demo_plot.png' in your file explorer!")

if __name__ == "__main__":
    main()

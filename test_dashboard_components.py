import os
import sys
sys.path.append(os.path.abspath('.'))

import config
from src.data.simulator import TimeSeriesSimulator
from src.edge.inference import EdgeInferenceEngine

print("Checking model files...")
model_path = os.path.join(config.MODELS_DIR, 'lstm_anomaly_detector.h5')
stats_path = os.path.join(config.MODELS_DIR, 'lstm_anomaly_detector_stats.npz')
scaler_path = os.path.join(config.MODELS_DIR, 'scaler.joblib')

print(f"model_path exists: {os.path.exists(model_path)}")
print(f"stats_path exists: {os.path.exists(stats_path)}")
print(f"scaler_path exists: {os.path.exists(scaler_path)}")

print("\nTrying to create EdgeInferenceEngine...")
try:
    engine = EdgeInferenceEngine(model_path, scaler_path)
    print("✅ EdgeInferenceEngine created successfully!")
    
    # Test processing a point
    sim = TimeSeriesSimulator()
    t, data = sim.generate_ecg_signal(duration=0.1)
    for dp in data:
        res = engine.process_data_point(dp)
        if res['ready']:
            print(f"  Test inference result: ready={res['ready']}, is_anomaly={res['is_anomaly']}, mse={res['mse']:.4f}")
            break
except Exception as e:
    print(f"❌ ERROR: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()

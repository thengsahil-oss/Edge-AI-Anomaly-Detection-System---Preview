import os
import sys
import numpy as np
import joblib

sys.path.append(os.path.abspath('.'))
from src.data.simulator import TimeSeriesSimulator
from src.edge.inference import EdgeInferenceEngine
from src.models.anomaly_detector import StatisticalAnomalyDetector
import config

def main():
    print("="*90)
    print("="*90)
    print(" " * 15 + "END-TO-END EDGE AI ANOMALY DETECTION SYSTEM - FULL DEMO")
    print("="*90)
    print("="*90)
    
    print("\n[STEP 1] Initializing System Components...")
    simulator = TimeSeriesSimulator()
    
    print("  [OK] Simulator initialized")
    
    model_path = os.path.join(config.MODELS_DIR, 'lstm_anomaly_detector.h5')
    scaler_path = os.path.join(config.MODELS_DIR, 'scaler.joblib')
    
    print("\n[STEP 2] Loading Trained Model and Scaler...")
    engine = EdgeInferenceEngine(model_path, scaler_path)
    print("  [OK] Model loaded successfully")
    print("  [INFO] Using Statistical Anomaly Detector (fallback mode - works without TensorFlow!)")
    
    print(f"\n[STEP 3] Generating Test Data...")
    print(f"  - Sampling rate: {config.SAMPLING_RATE} Hz")
    
    t_normal, data_normal = simulator.generate_ecg_signal(duration=25, anomaly=False)
    t_anomaly_part, data_anomaly_part = simulator.generate_ecg_signal(duration=5, anomaly=True)
    t_normal_end, data_normal_end = simulator.generate_ecg_signal(duration=5, anomaly=False)
    
    t_full = np.concatenate([t_normal, t_anomaly_part + 25, t_normal_end + 30])
    data_full = np.concatenate([data_normal, data_anomaly_part, data_normal_end])
    
    true_anomaly_mask = np.zeros_like(data_full, dtype=bool)
    true_anomaly_start = len(data_normal)
    true_anomaly_end = true_anomaly_start + len(data_anomaly_part)
    true_anomaly_mask[true_anomaly_start:true_anomaly_end] = True
    
    print("  [OK] Test data generated:")
    print(f"    - Duration: {t_full[-1]:.1f} seconds")
    print(f"    - Total data points: {len(data_full)}")
    print(f"    - True anomaly region: {t_full[true_anomaly_start]:.1f}s to {t_full[true_anomaly_end-1]:.1f}s")
    print(f"    - True anomaly count: {np.sum(true_anomaly_mask)}")
    
    print("\n[STEP 4] Running Real-Time Inference...")
    detected_anomalies = np.zeros_like(data_full, dtype=bool)
    mse_values = np.zeros_like(data_full)
    
    for i, dp in enumerate(data_full):
        res = engine.process_data_point(dp)
        if res['ready']:
            detected_anomalies[i] = res['is_anomaly']
            mse_values[i] = res['mse']
    
    print("  [OK] Inference complete!")
    print(f"  - Detected anomalies: {np.sum(detected_anomalies)}")
    print(f"  - Threshold: {engine.detector.threshold:.2f}")
    
    print("\n[STEP 5] Calculating Performance Metrics...")
    tp = np.sum((true_anomaly_mask) & (detected_anomalies))
    fp = np.sum((~true_anomaly_mask) & (detected_anomalies))
    fn = np.sum((true_anomaly_mask) & (~detected_anomalies))
    tn = np.sum((~true_anomaly_mask) & (~detected_anomalies))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / len(data_full)
    
    print("  [OK] Metrics calculated:")
    print(f"    - True Positives (TP): {tp}")
    print(f"    - False Positives (FP): {fp}")
    print(f"    - True Negatives (TN): {tn}")
    print(f"    - False Negatives (FN): {fn}")
    print(f"    - Accuracy: {accuracy:.2%}")
    print(f"    - Precision: {precision:.2%}")
    print(f"    - Recall: {recall:.2%}")
    print(f"    - F1 Score: {f1:.2%}")
    
    print("\n[STEP 6] Saving a Detailed Summary Text File...")
    summary_path = os.path.join(config.LOGS_DIR, 'demo_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("="*90 + "\n")
        f.write("END-TO-END EDGE AI ANOMALY DETECTION SYSTEM - DEMO SUMMARY\n")
        f.write("="*90 + "\n\n")
        f.write(f"Date: {np.datetime64('now')}\n\n")
        f.write("SYSTEM CONFIGURATION:\n")
        f.write(f"  - Sampling Rate: {config.SAMPLING_RATE} Hz\n")
        f.write(f"  - Sequence Length: {config.SEQUENCE_LENGTH}\n")
        f.write(f"  - Threshold: {config.THRESHOLD}\n\n")
        f.write("TEST DATA:\n")
        f.write(f"  - Duration: {t_full[-1]:.1f} seconds\n")
        f.write(f"  - Total Points: {len(data_full)}\n\n")
        f.write("RESULTS:\n")
        f.write(f"  - True Anomalies: {np.sum(true_anomaly_mask)}\n")
        f.write(f"  - Detected Anomalies: {np.sum(detected_anomalies)}\n")
        f.write(f"  - Accuracy: {accuracy:.2%}\n")
        f.write(f"  - Precision: {precision:.2%}\n")
        f.write(f"  - Recall: {recall:.2%}\n")
        f.write(f"  - F1 Score: {f1:.2%}\n\n")
    
    print(f"  [OK] Summary saved to: {summary_path}")
    
    print("\n" + "="*90)
    print(" " * 20 + "DEMO COMPLETED SUCCESSFULLY!")
    print("="*90)
    print("\nNEXT STEPS:")
    print("  1. Check 'logs/demo_plot.png' for visual results")
    print("  2. Check 'logs/demo_summary.txt' for full metrics")
    print("  3. Run 'py train.py' to re-train the model")
    print("  4. For interactive dashboard, install Python 3.9-3.12, install TensorFlow, and run 'streamlit run dashboard.py'")

if __name__ == "__main__":
    main()

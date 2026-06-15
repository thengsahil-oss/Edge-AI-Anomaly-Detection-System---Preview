import os
import numpy as np
import sys

sys.path.append(os.path.abspath('.'))
from src.data.simulator import TimeSeriesSimulator
from src.edge.inference import EdgeInferenceEngine
import config

def main():
    print("="*70)
    print("  Edge AI Anomaly Detection System - DEMO")
    print("="*70)
    
    # Load model
    model_path = os.path.join(config.MODELS_DIR, 'lstm_anomaly_detector.h5')
    scaler_path = os.path.join(config.MODELS_DIR, 'scaler.joblib')
    
    print("\n[1/4] Loading model...")
    engine = EdgeInferenceEngine(model_path, scaler_path)
    print("OK: Model loaded!")
    
    # Generate test data with anomalies
    print("\n[2/4] Generating test data with anomalies...")
    simulator = TimeSeriesSimulator()
    t_normal, data_normal = simulator.generate_ecg_signal(duration=25, anomaly=False)
    t_anomaly_part, data_anomaly_part = simulator.generate_ecg_signal(duration=5, anomaly=True)
    
    # Combine data: 25s normal, 5s with anomaly, 5s normal
    t = np.concatenate([t_normal, t_anomaly_part + 25, t_normal[:int(5*config.SAMPLING_RATE)] + 30])
    data = np.concatenate([data_normal, data_anomaly_part, data_normal[:int(5*config.SAMPLING_RATE)]])
    
    # Mark true anomalies (second segment)
    true_anomaly_start = len(data_normal)
    true_anomaly_end = len(data_normal) + len(data_anomaly_part)
    
    print(f"OK: Test data generated: {len(data)} points")
    print(f"   - True anomaly from t={t[true_anomaly_start]:.1f}s to t={t[true_anomaly_end-1]:.1f}s")
    
    # Process data and collect results
    print("\n[3/4] Processing data and detecting anomalies...")
    detected_anomaly_times = []
    detected_anomaly_values = []
    normal_times = []
    normal_values = []
    true_anomaly_times = []
    true_anomaly_values = []
    
    for i, dp in enumerate(data):
        res = engine.process_data_point(dp)
        
        # Track true vs detected
        is_true_anomaly = (i >= true_anomaly_start) and (i < true_anomaly_end)
        if is_true_anomaly:
            true_anomaly_times.append(t[i])
            true_anomaly_values.append(dp)
        
        if res['ready']:
            if res['is_anomaly']:
                detected_anomaly_times.append(t[i])
                detected_anomaly_values.append(dp)
            else:
                normal_times.append(t[i])
                normal_values.append(dp)
        else:
            normal_times.append(t[i])
            normal_values.append(dp)
    
    print(f"OK: Processing complete!")
    print(f"   - Total points: {len(data)}")
    print(f"   - True anomaly points: {len(true_anomaly_times)}")
    print(f"   - Detected anomalies: {len(detected_anomaly_times)}")
    print(f"   - Threshold: {engine.detector.threshold}")
    
    # Try to plot with matplotlib
    print("\n[4/4] Plotting results...")
    try:
        import matplotlib.pyplot as plt
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
        
        # Top plot: signal with true and detected anomalies
        ax1.scatter(normal_times, normal_values, c='blue', s=3, alpha=0.6, label='Normal (detected)')
        ax1.scatter(true_anomaly_times, true_anomaly_values, c='orange', s=15, marker='o', label='True Anomaly', alpha=0.7)
        ax1.scatter(detected_anomaly_times, detected_anomaly_values, c='red', s=20, marker='x', label='Detected Anomaly', alpha=0.8)
        
        ax1.set_title("ECG-like Signal: True vs Detected Anomalies")
        ax1.set_ylabel("Signal Value")
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        
        # Bottom plot: zoom on anomaly region
        zoom_start = t[true_anomaly_start] - 2
        zoom_end = t[true_anomaly_end] + 2
        mask = (t >= zoom_start) & (t <= zoom_end)
        
        ax2.scatter(t[mask], data[mask], c='blue', s=5, alpha=0.8, label='Signal')
        ax2.scatter(
            [tt for tt in true_anomaly_times if tt >= zoom_start and tt <= zoom_end],
            [tv for tv, tt in zip(true_anomaly_values, true_anomaly_times) if tt >= zoom_start and tt <= zoom_end],
            c='orange', s=30, marker='o', label='True Anomaly', alpha=0.8
        )
        ax2.scatter(
            [dt for dt in detected_anomaly_times if dt >= zoom_start and dt <= zoom_end],
            [dv for dv, dt in zip(detected_anomaly_values, detected_anomaly_times) if dt >= zoom_start and dt <= zoom_end],
            c='red', s=40, marker='x', label='Detected Anomaly', alpha=0.9
        )
        
        ax2.set_title(f"Zoom on Anomaly Region ({zoom_start:.1f}s to {zoom_end:.1f}s)")
        ax2.set_xlabel("Time (seconds)")
        ax2.set_ylabel("Signal Value")
        ax2.legend(loc='upper right')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(config.LOGS_DIR, 'demo_plot.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"OK: Plot saved to: {plot_path}")
        plt.close()
        
    except ImportError:
        print("INFO: Matplotlib not available, skipping plot")
    
    print("\n" + "="*70)
    print("  DEMO COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    main()

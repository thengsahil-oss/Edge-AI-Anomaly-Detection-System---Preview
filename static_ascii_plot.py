import os
import sys
import numpy as np

sys.path.append(os.path.abspath('.'))
from src.data.simulator import TimeSeriesSimulator
from src.edge.inference import EdgeInferenceEngine
import config

def main():
    model_path = os.path.join(config.MODELS_DIR, 'lstm_anomaly_detector.h5')
    scaler_path = os.path.join(config.MODELS_DIR, 'scaler.joblib')
    
    print("="*80)
    print(" " * 15 + "EDGE AI ANOMALY DETECTION - ASCII PLOT DEMO")
    print("="*80)
    
    print("\n1. Loading model...")
    engine = EdgeInferenceEngine(model_path, scaler_path)
    print("   [OK] Model loaded!")
    
    print("\n2. Generating test data...")
    simulator = TimeSeriesSimulator()
    t_normal, data_normal = simulator.generate_ecg_signal(duration=20, anomaly=False)
    t_anomaly, data_anomaly = simulator.generate_ecg_signal(duration=2, anomaly=True)
    t_end, data_end = simulator.generate_ecg_signal(duration=3, anomaly=False)
    
    t_total = np.concatenate([t_normal, t_anomaly + 20, t_end + 22])
    data_total = np.concatenate([data_normal, data_anomaly, data_end])
    
    true_anomaly_start = len(data_normal)
    true_anomaly_end = true_anomaly_start + len(data_anomaly)
    
    print("   [OK] Data generated!")
    print(f"   - Total points: {len(data_total)}")
    print(f"   - True anomaly: t=20s to t=22s")
    
    print("\n3. Detecting anomalies...")
    detected = []
    mses = []
    for dp in data_total:
        res = engine.process_data_point(dp)
        if res['ready']:
            detected.append(res['is_anomaly'])
            mses.append(res['mse'])
        else:
            detected.append(False)
            mses.append(0.0)
    
    print("   [OK] Detection complete!")
    print(f"   - Anomalies detected: {sum(detected)}")
    
    print("\n" + "="*80)
    print(" " * 30 + "ASCII PLOT")
    print("="*80)
    print("")
    print("  TIME    SIGNAL PLOT (normal=*, anomaly=X, true anomaly=[###])")
    print("-"*80)
    
    # Downsample for ASCII plot
    step = max(1, len(data_total) // 80)
    downsampled_indices = np.arange(0, len(data_total), step)
    
    data_min = np.min(data_total)
    data_max = np.max(data_total)
    data_range = data_max - data_min
    
    plot_height = 20
    plot_width = len(downsampled_indices)
    
    plot_grid = [[' ' for _ in range(plot_width)] for _ in range(plot_height)]
    
    for i_plot, idx in enumerate(downsampled_indices):
        val = data_total[idx]
        normalized_val = (val - data_min) / data_range
        row_idx = int((1 - normalized_val) * (plot_height - 1))
        row_idx = max(0, min(plot_height - 1, row_idx))
        
        is_detected = detected[idx]
        is_true = (idx >= true_anomaly_start) and (idx < true_anomaly_end)
        
        if is_true and is_detected:
            char = "X"
        elif is_true:
            char = "#"
        elif is_detected:
            char = "!"
        else:
            char = "*"
        
        plot_grid[row_idx][i_plot] = char
    
    for row in plot_grid:
        print("   " + "".join(row))
    
    print("-"*80)
    print("   Legend: * = normal, X = detected anomaly, # = true anomaly, ! = false positive")
    print("="*80)
    print("\nDEMO COMPLETE!")
    print("\nFor a full visual plot, open 'logs/demo_plot.png' in your file explorer!")

if __name__ == "__main__":
    main()

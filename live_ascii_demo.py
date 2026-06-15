import os
import sys
import time
import numpy as np

sys.path.append(os.path.abspath('.'))
from src.data.simulator import TimeSeriesSimulator
from src.edge.inference import EdgeInferenceEngine
import config

def main():
    model_path = os.path.join(config.MODELS_DIR, 'lstm_anomaly_detector.h5')
    scaler_path = os.path.join(config.MODELS_DIR, 'scaler.joblib')
    
    print("="*80)
    print(" " * 15 + "EDGE AI ANOMALY DETECTION - LIVE ASCII SIMULATION")
    print("="*80)
    print("\nLoading model...")
    
    try:
        engine = EdgeInferenceEngine(model_path, scaler_path)
        simulator = TimeSeriesSimulator()
        print("Model loaded! Starting live simulation in 2 seconds...")
        time.sleep(2)
    except Exception as e:
        print(f"Error: {e}")
        return
    
    buffer_size = 60
    signal_buffer = []
    anomaly_buffer = []
    anomaly_count = 0
    
    print("\n" + "="*80)
    print(" " * 5 + "TIME (s) | SIGNAL VALUE | ANOMALY? | MSE/Z-SCORE²")
    print("-"*80)
    
    start_time = time.time()
    
    try:
        for step in range(500):
            current_time = time.time() - start_time
            
            t_chunk, data_chunk = simulator.generate_ecg_signal(duration=0.02, anomaly=(np.random.rand() < 0.15))
            
            for dp in data_chunk:
                res = engine.process_data_point(dp)
                
                signal_buffer.append(dp)
                if len(signal_buffer) > buffer_size:
                    signal_buffer.pop(0)
                
                is_anom = False
                mse_val = 0.0
                
                if res['ready']:
                    is_anom = res['is_anomaly']
                    mse_val = res['mse']
                    if is_anom:
                        anomaly_count += 1
                
                anomaly_buffer.append(is_anom)
                if len(anomaly_buffer) > buffer_size:
                    anomaly_buffer.pop(0)
                
                # Print ASCII plot line
                norm_val = (dp - (-5)) / 30  # Normalize to 0-1 for plotting
                plot_pos = int(norm_val * 40)
                plot_pos = max(0, min(40, plot_pos))
                
                plot_line = " " * 41
                plot_line_list = list(plot_line)
                
                if is_anom:
                    plot_line_list[plot_pos] = "X"
                    anomaly_str = "  [ANOMALY!]"
                else:
                    plot_line_list[plot_pos] = "*"
                    anomaly_str = "           "
                
                plot_line = "".join(plot_line_list)
                
                print(f"  {current_time:8.2f} | {dp:12.4f} | {anomaly_str} | {mse_val:10.4f}   | {plot_line}")
                
                time.sleep(0.005)
                
    except KeyboardInterrupt:
        print("\n" + "-"*80)
        print("Simulation stopped by user.")
    
    print("\n" + "="*80)
    print("SIMULATION SUMMARY:")
    print(f"  Total anomalies detected: {anomaly_count}")
    print(f"  Threshold used: {engine.detector.threshold:.2f}")
    print("="*80)

if __name__ == "__main__":
    main()

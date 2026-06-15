import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

sys.path.append(os.path.abspath('.'))
from src.data.simulator import TimeSeriesSimulator
from src.edge.inference import EdgeInferenceEngine
import config

def main():
    print("Loading model...")
    model_path = os.path.join(config.MODELS_DIR, 'lstm_anomaly_detector.h5')
    scaler_path = os.path.join(config.MODELS_DIR, 'scaler.joblib')
    
    try:
        engine = EdgeInferenceEngine(model_path, scaler_path)
        simulator = TimeSeriesSimulator()
        print("Model loaded successfully! Starting live simulation...")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Setup plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    
    max_points = 500
    times = []
    values = []
    anomaly_flags = []
    mse_values = []
    
    # Initial plots
    line1, = ax1.plot([], [], 'b-', label='Signal', linewidth=0.7)
    scat1_normal, = ax1.plot([], [], 'go', markersize=2, label='Normal')
    scat1_anomaly, = ax1.plot([], [], 'rx', markersize=8, label='Anomaly')
    ax1.set_ylabel('Signal Value')
    ax1.set_title('Edge AI Anomaly Detection - Live Simulation')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    line2, = ax2.plot([], [], 'g-', label='MSE', linewidth=0.7)
    line2_threshold, = ax2.plot([], [], 'r--', label='Threshold', linewidth=1)
    ax2.set_xlabel('Time (data points)')
    ax2.set_ylabel('MSE / Z-score²')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    time_counter = 0
    
    def init():
        line1.set_data([], [])
        scat1_normal.set_data([], [])
        scat1_anomaly.set_data([], [])
        line2.set_data([], [])
        line2_threshold.set_data([], [])
        return line1, scat1_normal, scat1_anomaly, line2, line2_threshold
    
    def update(frame):
        nonlocal time_counter
        
        # Generate new data point
        t_chunk, data_chunk = simulator.generate_ecg_signal(duration=0.05, anomaly=(np.random.rand() < 0.1))
        
        for dp in data_chunk:
            res = engine.process_data_point(dp)
            times.append(time_counter)
            values.append(dp)
            
            if len(times) > max_points:
                times.pop(0)
                values.pop(0)
                if len(anomaly_flags) > max_points:
                    anomaly_flags.pop(0)
                if len(mse_values) > max_points:
                    mse_values.pop(0)
            
            if res['ready']:
                is_anom = res['is_anomaly']
                mse = res['mse']
                anomaly_flags.append(is_anom)
                mse_values.append(mse)
            else:
                anomaly_flags.append(False)
                mse_values.append(0.0)
            
            time_counter += 1
        
        # Update plots
        line1.set_data(times, values)
        
        normal_x = [times[i] for i in range(len(times)) if not anomaly_flags[i]]
        normal_y = [values[i] for i in range(len(times)) if not anomaly_flags[i]]
        anomaly_x = [times[i] for i in range(len(times)) if anomaly_flags[i]]
        anomaly_y = [values[i] for i in range(len(times)) if anomaly_flags[i]]
        
        scat1_normal.set_data(normal_x, normal_y)
        scat1_anomaly.set_data(anomaly_x, anomaly_y)
        
        if len(mse_values) > 0 and len(times) > 0:
            line2.set_data(times[-len(mse_values):], mse_values)
            line2_threshold.set_data(times[-len(mse_values):], [engine.detector.threshold] * len(mse_values))
        
        # Auto-scale axes
        ax1.relim()
        ax1.autoscale_view()
        ax2.relim()
        ax2.autoscale_view()
        
        return line1, scat1_normal, scat1_anomaly, line2, line2_threshold
    
    ani = FuncAnimation(fig, update, init_func=init, frames=200, interval=50, blit=False)
    
    plt.show()
    print("Simulation complete!")

if __name__ == "__main__":
    main()

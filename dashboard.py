import streamlit as st
import numpy as np
import os
from collections import deque
import sys

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from src.data.simulator import TimeSeriesSimulator
from src.edge.inference import EdgeInferenceEngine
import config

st.set_page_config(page_title="Edge AI Anomaly Detection Dashboard", layout="wide")
st.title("Edge AI Anomaly Detection System")

def main():
    model_path = os.path.join(config.MODELS_DIR, 'lstm_anomaly_detector.h5')
    stats_path = os.path.join(config.MODELS_DIR, 'lstm_anomaly_detector_stats.npz')
    scaler_path = os.path.join(config.MODELS_DIR, 'scaler.joblib')
    
    model_exists = os.path.exists(model_path) or os.path.exists(stats_path)
    if not model_exists or not os.path.exists(scaler_path):
        st.error("Model not found! Please train the model first using train.py")
        return
    
    simulator = TimeSeriesSimulator()
    engine = EdgeInferenceEngine(model_path, scaler_path)
    
    max_points = 250
    data_buffer = deque(maxlen=max_points)
    anomaly_buffer = deque(maxlen=max_points)
    mse_buffer = deque(maxlen=max_points)
    
    # Placeholders
    status_text = st.empty()
    col1, col2 = st.columns(2)
    with col1:
        signal_chart = st.empty()
    with col2:
        mse_chart = st.empty()
    
    anomaly_count = 0
    
    # Simulate and display data in chunks
    for _ in range(100):
        t, test_data = simulator.generate_ecg_signal(duration=0.2, anomaly=(np.random.rand() < 0.2))
        
        for dp in test_data:
            res = engine.process_data_point(dp)
            data_buffer.append(dp)
            
            if res['ready']:
                is_anom = bool(res['is_anomaly'])
                anomaly_buffer.append(1 if is_anom else 0)
                # Convert numpy array to scalar
                mse_val = float(res['mse'][0]) if isinstance(res['mse'], np.ndarray) else float(res['mse'])
                mse_buffer.append(mse_val)
                
                if is_anom:
                    anomaly_count += 1
                
                status_text.metric("Status", "ANOMALY DETECTED" if is_anom else "Normal", delta_color="inverse")
            else:
                anomaly_buffer.append(0)
                mse_buffer.append(0.0)
            
            # Update charts when we have enough data
            if len(data_buffer) > 10:
                chart_data = {
                    'Time': list(range(len(data_buffer))),
                    'Signal': list(data_buffer),
                    'Anomaly': [a * (max(data_buffer) if max(data_buffer) != 0 else 1) for a in anomaly_buffer]
                }
                with col1:
                    signal_chart.line_chart(chart_data, x='Time', y=['Signal', 'Anomaly'])
                
                if len(mse_buffer) > 10:
                    mse_chart_data = {
                        'Time': list(range(len(mse_buffer))),
                        'MSE': list(mse_buffer),
                        'Threshold': [engine.detector.threshold] * len(mse_buffer)
                    }
                    with col2:
                        mse_chart.line_chart(mse_chart_data, x='Time', y=['MSE', 'Threshold'])
        
        st.metric("Total Anomalies", anomaly_count)
    
    st.success("Simulation complete! Refresh to run again!")

if __name__ == "__main__":
    main()

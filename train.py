import os
import numpy as np
import joblib
import sys

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from src.data.simulator import TimeSeriesSimulator
from src.data.preprocessing import TimeSeriesPreprocessor
from src.models.anomaly_detector import LSTMAnomalyDetector
import config


def main():
    print("=== Generating training data ===")
    simulator = TimeSeriesSimulator()
    t, ecg_data = simulator.generate_ecg_signal(duration=300, anomaly=False)
    
    print("=== Preprocessing data ===")
    preprocessor = TimeSeriesPreprocessor()
    scaled_data, sequences = preprocessor.fit_transform(ecg_data)
    
    print("=== Training model ===")
    detector = LSTMAnomalyDetector()
    history = detector.train(sequences, epochs=config.EPOCHS, batch_size=config.BATCH_SIZE)
    
    print("=== Saving model ===")
    model_path = os.path.join(config.MODELS_DIR, 'lstm_anomaly_detector.h5')
    detector.save_model(model_path)
    
    scaler_path = os.path.join(config.MODELS_DIR, 'scaler.joblib')
    joblib.dump(preprocessor.scaler, scaler_path)
    
    # Try to plot training history if matplotlib is available
    try:
        import matplotlib.pyplot as plt
        print("=== Plotting training history ===")
        plt.figure(figsize=(10, 4))
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title('Model Training History')
        plt.xlabel('Epoch')
        plt.ylabel('Loss (MSE)')
        plt.legend()
        plt.savefig(os.path.join(config.LOGS_DIR, 'training_history.png'))
        plt.close()
    except ImportError:
        print("INFO: Matplotlib not available, skipping training history plot")
    
    print("=== Training complete! ===")
    print(f"Model saved to: {model_path}")
    print(f"Threshold: {detector.threshold:.4f}")


if __name__ == "__main__":
    main()

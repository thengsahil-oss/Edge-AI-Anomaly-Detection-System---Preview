import sys, os
sys.path.append(os.path.abspath('.'))

from src.data.simulator import TimeSeriesSimulator
from src.data.preprocessing import TimeSeriesPreprocessor

print("🧪 Testing Simulator...")
sim = TimeSeriesSimulator()
t, ecg = sim.generate_ecg_signal(duration=2, anomaly=False)
print(f"   ✓ ECG: {len(ecg)} points at 250 Hz")

print("\n🧪 Testing Preprocessor...")
preproc = TimeSeriesPreprocessor(sequence_length=50)
scaled, seqs = preproc.fit_transform(ecg)
print(f"   ✓ Scaled data shape: {scaled.shape}")
print(f"   ✓ Sequences shape: {seqs.shape}")

print("\n✅ All basic tests passed!")

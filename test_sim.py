import sys, os
sys.path.append(os.path.abspath('.'))

from src.data.simulator import TimeSeriesSimulator
import config

sim = TimeSeriesSimulator()

print("Testing ECG simulator...")
t, ecg_normal = sim.generate_ecg_signal(10, anomaly=False)
print(f"✓ Normal ECG generated: {len(ecg_normal)} points")

t, ecg_anom = sim.generate_ecg_signal(10, anomaly=True)
print(f"✓ Anomalous ECG generated: {len(ecg_anom)} points")

print("\nTesting industrial sensor...")
t, ind_normal = sim.generate_industrial_sensor(10, anomaly=False)
print(f"✓ Normal industrial sensor: {len(ind_normal)} points")

t, ind_anom = sim.generate_industrial_sensor(10, anomaly=True)
print(f"✓ Anomalous industrial sensor: {len(ind_anom)} points")

print("\n✅ All simulator tests passed!")

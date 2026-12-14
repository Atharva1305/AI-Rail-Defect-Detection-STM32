
# Atharva Rajendra Bhagwat
# Roll No. 04
# Signal Processing Module Test

import numpy as np
from signal_processing import (
    calculate_features,
    analyze_sensor,
    low_pass_filter
)

# Generate 3 seconds of simulated vibration data
sampling_rate = 30
duration = 3

t = np.arange(0, duration, 1 / sampling_rate)

# Simulated vibration: 5 Hz + 8 Hz components
vibration = (
    500 * np.sin(2 * np.pi * 5 * t)
    + 200 * np.sin(2 * np.pi * 8 * t)
)

# Add gravity offset to Z-axis
ax = vibration
ay = 300 * np.sin(2 * np.pi * 4 * t)
az = 16384 + 250 * np.sin(2 * np.pi * 6 * t)

print("\n===== SIGNAL PROCESSING TEST =====")

features = calculate_features(ax, sampling_rate)

print("\nX-axis features:")
for name, value in features.items():
    print(f"{name}: {value:.4f}")

sensor_features = analyze_sensor(
    ax, ay, az, sampling_rate
)

print("\nAll-axis analysis:")
for axis, values in sensor_features.items():
    print(f"\n{axis}-axis:")
    for name, value in values.items():
        print(f"  {name}: {value:.4f}")

filtered = low_pass_filter(
    ax, sampling_rate, cutoff=10
)

print("\nFiltered signal samples:")
print(filtered[:10])

print("\nTEST COMPLETED SUCCESSFULLY")

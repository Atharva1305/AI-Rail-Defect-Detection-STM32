# Atharva Rajendra Bhagwat
# Roll No. 04
# AI-Based Acoustic Wave Monitoring System
# Synthetic ML Dataset Generator

import numpy as np
import pandas as pd
from signal_processing import calculate_features

np.random.seed(42)

SAMPLING_RATE = 30
DURATION = 3
SAMPLES = SAMPLING_RATE * DURATION

dataset = []

def generate_signal(abnormal=False):
    t = np.arange(SAMPLES) / SAMPLING_RATE

    if not abnormal:
        signal = (
            400 * np.sin(2 * np.pi * 5 * t)
            + 100 * np.random.normal(size=SAMPLES)
        )
    else:
        signal = (
            1100 * np.sin(2 * np.pi * 8 * t)
            + 500 * np.sin(2 * np.pi * 12 * t)
            + 250 * np.random.normal(size=SAMPLES)
        )

        signal[np.random.randint(0, SAMPLES)] += 1800

    return signal


for label in [0, 1]:
    for sample in range(300):

        ax = generate_signal(abnormal=(label == 1))
        ay = generate_signal(abnormal=(label == 1))
        az = generate_signal(abnormal=(label == 1))

        features_x = calculate_features(ax, SAMPLING_RATE)
        features_y = calculate_features(ay, SAMPLING_RATE)
        features_z = calculate_features(az, SAMPLING_RATE)

        row = {}

        for axis, features in [
            ("X", features_x),
            ("Y", features_y),
            ("Z", features_z)
        ]:
            for feature_name, value in features.items():
                row[f"{axis}_{feature_name}"] = value

        row["Label"] = label
        row["Class"] = (
            "Healthy experimental setup"
            if label == 0
            else "Abnormal experimental setup"
        )

        dataset.append(row)


df = pd.DataFrame(dataset)
df.to_csv("rail_vibration_dataset.csv", index=False)

print("DATASET GENERATED SUCCESSFULLY")
print("Total samples:", len(df))
print("\nClass distribution:")
print(df["Class"].value_counts())
print("\nDataset shape:", df.shape)
print("\nFirst five rows:")
print(df.head())
# Atharva Rajendra Bhagwat
# Roll No. 04
# AI-Based Acoustic Wave Monitoring System
# ML Prediction Testing

import numpy as np
import joblib
import pandas as pd

from signal_processing import calculate_features

# Load trained model
model = joblib.load("rail_health_model.pkl")
feature_names = joblib.load("model_features.pkl")

SAMPLING_RATE = 30
SAMPLES = 90

def generate_test_signal(abnormal=False):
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


def predict_setup(abnormal=False):
    features = {}

    for axis in ["X", "Y", "Z"]:
        signal = generate_test_signal(abnormal)

        axis_features = calculate_features(
            signal,
            SAMPLING_RATE
        )

        for name, value in axis_features.items():
            features[f"{axis}_{name}"] = value

    input_data = pd.DataFrame(
    [[features[name] for name in feature_names]],
    columns=feature_names
)

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    class_name = (
        "Healthy experimental setup"
        if prediction == 0
        else "Abnormal experimental setup"
    )

    print("\nPrediction:", class_name)
    print("Healthy probability:", round(probability[0] * 100, 2), "%")
    print("Abnormal probability:", round(probability[1] * 100, 2), "%")


print("===== RAIL HEALTH AI TEST =====")

print("\nTest 1: Healthy simulated signal")
predict_setup(abnormal=False)

print("\nTest 2: Abnormal simulated signal")
predict_setup(abnormal=True)

print("\nPREDICTION TEST COMPLETED")
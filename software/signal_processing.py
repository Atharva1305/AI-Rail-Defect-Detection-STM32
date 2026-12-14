
# Atharva Rajendra Bhagwat
# Roll No. 04
# AI-Based Acoustic Wave Monitoring System
# Signal Processing Module

import numpy as np
from scipy.signal import butter, filtfilt


def calculate_features(signal, sampling_rate=37.7):
    """
    Calculate vibration features from one acceleration axis.
    Input signal is in raw MPU6050 counts.
    """

    signal = np.asarray(signal, dtype=float)

    if len(signal) < 20:
        raise ValueError("At least 20 samples are required.")

    # Convert raw MPU6050 readings to g (configured +/-4g range)
    signal_g = signal / 8192.0

    # Remove DC component (gravity and sensor offset)
    signal_centered = signal_g - np.mean(signal_g)

    # Time-domain features
    rms = np.sqrt(np.mean(signal_centered ** 2))
    peak = np.max(np.abs(signal_centered))
    std_dev = np.std(signal_centered)
    peak_to_peak = np.ptp(signal_centered)

    # Frequency-domain analysis
    fft_values = np.fft.rfft(signal_centered)
    frequencies = np.fft.rfftfreq(
        len(signal_centered),
        d=1.0 / sampling_rate
    )

    magnitude = np.abs(fft_values)

    dominant_frequency = (
        frequencies[np.argmax(magnitude[1:]) + 1]
        if len(magnitude) > 1 else 0.0
    )

    return {
        "RMS_g": float(rms),
        "Peak_g": float(peak),
        "StdDev_g": float(std_dev),
        "PeakToPeak_g": float(peak_to_peak),
        "DominantFrequency_Hz": float(dominant_frequency)
    }



def analyze_sensor(ax, ay, az, sampling_rate=37.7):
    """
    Analyze all three acceleration axes of one MPU6050.
    """

    return {
        "X": calculate_features(ax, sampling_rate),
        "Y": calculate_features(ay, sampling_rate),
        "Z": calculate_features(az, sampling_rate)
    }


def low_pass_filter(signal, sampling_rate=37.7, cutoff=10):
    """
    Optional low-pass Butterworth filter.
    """

    signal = np.asarray(signal, dtype=float)

    if len(signal) < 20:
        raise ValueError("At least 20 samples are required.")

    nyquist = sampling_rate / 2

    if not 0 < cutoff < nyquist:
        raise ValueError("Cutoff must be between 0 and Nyquist.")

    b, a = butter(4, cutoff / nyquist, btype="low")

    return filtfilt(b, a, signal)

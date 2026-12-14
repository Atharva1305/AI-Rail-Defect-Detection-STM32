# Atharva Rajendra Bhagwat
# Roll No. 04
# AI-Based Acoustic Wave Monitoring System
# Continuous Live STM32 + Random Forest Monitoring Dashboard

import time
from collections import deque

import joblib
import numpy as np
import pandas as pd
import serial
import streamlit as st

from signal_processing import calculate_features

MODEL_FILE = "rail_health_model.pkl"
FEATURE_FILE = "model_features.pkl"
DEFAULT_PORT = "COM6"
BAUD_RATE = 115200
SAMPLING_RATE = 37.7  # Estimated from recorded serial data
WINDOW_SECONDS = 2.0
WINDOW_SAMPLES = max(20, round(SAMPLING_RATE * WINDOW_SECONDS))
PREDICTION_HISTORY = 5
RAW_BUFFER_SIZE = 300
REFRESH_INTERVAL = "1s"

SENSOR_COLUMNS = [
    "MPU1_AX", "MPU1_AY", "MPU1_AZ",
    "MPU2_AX", "MPU2_AY", "MPU2_AZ",
]
DATA_COLUMNS = ["Sample"] + SENSOR_COLUMNS

CLASS_LABELS = {
    "stationary_baseline": "STATIONARY BASELINE",
    "healthy_tapping": "HEALTHY EXPERIMENTAL SECTION",
    "abnormal_tapping": "ABNORMAL-LIKE VIBRATION",
}

st.set_page_config(
    page_title="AI Rail Health Monitoring",
    page_icon="🚆",
    layout="wide",
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE), list(joblib.load(FEATURE_FILE))

st.title("🚆 AI-Based Rail Health Monitoring System")
st.caption(
    "STM32F411 | Dual MPU6050 | Continuous Signal Processing | "
    "Random Forest Classification"
)
st.info(
    "Experimental prototype: classifications describe vibration patterns "
    "learned from the collected test recordings. This system has not been "
    "validated for detecting real railway cracks or defects."
)

try:
    model, feature_names = load_model()
except Exception as error:
    st.error(f"Could not load the trained model or feature list: {error}")
    st.stop()


def extract_all_features(data):
    features = {}
    sensors = {
        "MPU1": ["MPU1_AX", "MPU1_AY", "MPU1_AZ"],
        "MPU2": ["MPU2_AX", "MPU2_AY", "MPU2_AZ"],
    }

    for sensor, axes in sensors.items():
        for axis in axes:
            axis_name = axis.split("_")[1]
            values = data[axis].to_numpy(dtype=float)
            axis_features = calculate_features(
                values, sampling_rate=SAMPLING_RATE
            )
            for name, value in axis_features.items():
                features[f"{sensor}_{axis_name}_{name}"] = value

    missing = [name for name in feature_names if name not in features]
    if missing:
        raise ValueError(
            "Feature names do not match model_features.pkl. "
            f"Missing features: {missing}"
        )
    return features


def initialize_state():
    defaults = {
        "serial_conn": None,
        "serial_port": DEFAULT_PORT,
        "serial_byte_buffer": b"",
        "raw_records": deque(maxlen=RAW_BUFFER_SIZE),
        "prediction_history": deque(maxlen=PREDICTION_HISTORY),
        "last_data_time": None,
        "total_samples": 0,
        "last_sample_number": None,
        "missing_sequence_count": 0,
        "latest_prediction": None,
        "latest_probabilities": None,
        "latest_features": None,
        "latest_window": None,
        "latest_window_clipped": False,
        "last_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_state()


def close_serial_connection():
    connection = st.session_state.get("serial_conn")
    if connection is not None:
        try:
            if connection.is_open:
                connection.close()
        except Exception:
            pass
    st.session_state["serial_conn"] = None


def start_serial_connection(port):
    close_serial_connection()
    connection = serial.Serial(
        port=port,
        baudrate=BAUD_RATE,
        timeout=0,
        write_timeout=0,
    )
    # Opening the port may reset the STM32.
    time.sleep(2)
    connection.reset_input_buffer()

    st.session_state["serial_conn"] = connection
    st.session_state["serial_port"] = port
    st.session_state["serial_byte_buffer"] = b""
    st.session_state["raw_records"] = deque(maxlen=RAW_BUFFER_SIZE)
    st.session_state["prediction_history"] = deque(maxlen=PREDICTION_HISTORY)
    st.session_state["last_data_time"] = None
    st.session_state["total_samples"] = 0
    st.session_state["last_sample_number"] = None
    st.session_state["missing_sequence_count"] = 0
    st.session_state["latest_prediction"] = None
    st.session_state["latest_probabilities"] = None
    st.session_state["latest_features"] = None
    st.session_state["latest_window"] = None
    st.session_state["latest_window_clipped"] = False
    st.session_state["last_error"] = None


def read_available_serial_rows():
    connection = st.session_state.get("serial_conn")
    if connection is None or not connection.is_open:
        return 0

    waiting = connection.in_waiting
    if waiting <= 0:
        return 0

    st.session_state["serial_byte_buffer"] += connection.read(waiting)
    lines = st.session_state["serial_byte_buffer"].split(b"\n")
    st.session_state["serial_byte_buffer"] = lines[-1]
    added = 0

    for raw_line in lines[:-1]:
        line = raw_line.decode("utf-8", errors="ignore").strip()
        if not line:
            continue
        values = line.split(",")
        if len(values) != 7:
            continue
        try:
            row = [int(value.strip()) for value in values]
        except ValueError:
            continue

        sample_number = row[0]
        previous = st.session_state["last_sample_number"]
        if previous is not None:
            difference = sample_number - previous
            if difference > 1:
                st.session_state["missing_sequence_count"] += difference - 1

        st.session_state["last_sample_number"] = sample_number
        st.session_state["raw_records"].append(row)
        st.session_state["total_samples"] += 1
        st.session_state["last_data_time"] = time.time()
        added += 1

    return added


def get_smoothed_prediction():
    history = list(st.session_state["prediction_history"])
    if not history:
        return None
    counts = {}
    for label in history:
        counts[label] = counts.get(label, 0) + 1
    best_label = max(counts, key=counts.get)
    return best_label if counts[best_label] >= 3 else "uncertain"


def analyze_latest_window():
    records = list(st.session_state["raw_records"])
    if len(records) < WINDOW_SAMPLES:
        return

    window = pd.DataFrame(records[-WINDOW_SAMPLES:], columns=DATA_COLUMNS)
    clipped = bool((window[SENSOR_COLUMNS].abs() >= 32760).any().any())
    st.session_state["latest_window"] = window
    st.session_state["latest_window_clipped"] = clipped

    if clipped:
        st.session_state["latest_prediction"] = None
        st.session_state["latest_probabilities"] = None
        st.session_state["latest_features"] = None
        return

    features = extract_all_features(window)
    model_input = pd.DataFrame(
        [[features[name] for name in feature_names]],
        columns=feature_names,
    )
    prediction = str(model.predict(model_input)[0])
    probabilities = model.predict_proba(model_input)[0]

    st.session_state["latest_prediction"] = prediction
    st.session_state["latest_probabilities"] = {
        str(label): float(probability)
        for label, probability in zip(model.classes_, probabilities)
    }
    st.session_state["latest_features"] = features
    st.session_state["prediction_history"].append(prediction)


def render_status():
    connection = st.session_state.get("serial_conn")
    if connection is None or not connection.is_open:
        st.warning("MONITORING STOPPED — connect to the STM32 to begin.")
        return

    last_data_time = st.session_state.get("last_data_time")
    if last_data_time is None or time.time() - last_data_time > 3:
        st.error("NO LIVE DATA — check STM32 power, wiring, and COM port.")
        return

    if len(st.session_state["raw_records"]) < WINDOW_SAMPLES:
        remaining = WINDOW_SAMPLES - len(st.session_state["raw_records"])
        st.info(f"COLLECTING INITIAL WINDOW — {remaining} more samples needed.")
        return

    if st.session_state["latest_window_clipped"]:
        st.warning(
            "CHECK DATA QUALITY — clipping detected. Prediction paused "
            "for this window; try a gentler tap."
        )
        return

    stable = get_smoothed_prediction()
    if stable is None:
        st.info("COLLECTING PREDICTIONS — please wait.")
    elif stable == "uncertain":
        st.warning("VIBRATION PATTERN UNCERTAIN — continue monitoring.")
    elif stable == "stationary_baseline":
        st.info("STATIONARY BASELINE — no tapping pattern currently detected.")
    elif stable == "healthy_tapping":
        st.success("HEALTHY EXPERIMENTAL SECTION — healthy-like tapping pattern.")
    elif stable == "abnormal_tapping":
        st.error("WARNING: ABNORMAL-LIKE VIBRATION PATTERN DETECTED.")


# Sidebar connection controls
st.sidebar.header("System Controls")
port = st.sidebar.text_input("Serial Port", value=st.session_state["serial_port"])
st.sidebar.caption(
    "Close PuTTY and rail_data_logger.py before connecting. "
    "Only one application can use COM6 at a time."
)

connected = (
    st.session_state["serial_conn"] is not None
    and st.session_state["serial_conn"].is_open
)
start_col, stop_col = st.sidebar.columns(2)

with start_col:
    start_clicked = st.button(
        "Start", type="primary", use_container_width=True, disabled=connected
    )
with stop_col:
    stop_clicked = st.button(
        "Stop", use_container_width=True, disabled=not connected
    )

if start_clicked:
    try:
        start_serial_connection(port.strip())
        st.sidebar.success(f"Connected to {port.strip()}")
    except Exception as error:
        st.session_state["last_error"] = str(error)
        st.sidebar.error(f"Connection failed: {error}")

if stop_clicked:
    close_serial_connection()
    st.sidebar.info("Monitoring stopped.")

st.sidebar.markdown("---")
st.sidebar.write("**Model information**")
st.sidebar.write("Algorithm: Random Forest")
st.sidebar.write(f"Features: {len(feature_names)}")
st.sidebar.write("Sensors: 2 × MPU6050")
st.sidebar.write("Accelerometer range: ±4g")
st.sidebar.write(f"Analysis window: {WINDOW_SECONDS:.1f} seconds")
st.sidebar.write("Dashboard refresh: approximately 1 second")


@st.fragment(run_every=REFRESH_INTERVAL)
def live_monitor():
    connection = st.session_state.get("serial_conn")
    if connection is not None and connection.is_open:
        try:
            read_available_serial_rows()
            if len(st.session_state["raw_records"]) >= WINDOW_SAMPLES:
                analyze_latest_window()
        except (serial.SerialException, OSError) as error:
            st.session_state["last_error"] = str(error)
            close_serial_connection()
        except Exception as error:
            st.session_state["last_error"] = str(error)

    st.subheader("Live Monitoring Status")
    render_status()

    if st.session_state.get("last_error"):
        st.error(f"Monitoring error: {st.session_state['last_error']}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Valid samples received", st.session_state["total_samples"])
    c2.metric("Current buffer", len(st.session_state["raw_records"]))
    c3.metric("Window size", f"{WINDOW_SAMPLES} samples")
    c4.metric("Missing sequence count", st.session_state["missing_sequence_count"])

    probabilities = st.session_state.get("latest_probabilities")
    prediction = st.session_state.get("latest_prediction")

    if probabilities:
        st.subheader("Current Model Probabilities")
        probability_columns = st.columns(len(model.classes_))
        for index, class_name in enumerate(model.classes_):
            probability_columns[index].metric(
                str(class_name).replace("_", " ").title(),
                f"{probabilities.get(str(class_name), 0.0) * 100:.1f}%",
            )
        st.caption(
            "Latest raw model output: "
            + CLASS_LABELS.get(prediction, str(prediction))
            + ". The main status uses majority voting over recent windows."
        )

    window = st.session_state.get("latest_window")
    if window is not None:
        st.divider()
        st.subheader("Live MPU6050 Vibration Signals")
        time_axis = np.arange(len(window), dtype=float) / SAMPLING_RATE
        chart_data = pd.DataFrame({
            "Time (seconds)": time_axis,
            "MPU1 X (g)": window["MPU1_AX"].to_numpy() / 8192.0,
            "MPU1 Y (g)": window["MPU1_AY"].to_numpy() / 8192.0,
            "MPU1 Z (g)": window["MPU1_AZ"].to_numpy() / 8192.0,
            "MPU2 X (g)": window["MPU2_AX"].to_numpy() / 8192.0,
            "MPU2 Y (g)": window["MPU2_AY"].to_numpy() / 8192.0,
            "MPU2 Z (g)": window["MPU2_AZ"].to_numpy() / 8192.0,
        })
        st.line_chart(
            chart_data.set_index("Time (seconds)"),
            height=330,
        )

    features = st.session_state.get("latest_features")
    if features:
        with st.expander("View extracted vibration features"):
            feature_table = pd.DataFrame(
                features.items(), columns=["Feature", "Value"]
            )
            st.dataframe(feature_table, use_container_width=True)

    records = list(st.session_state["raw_records"])
    if records:
        download_df = pd.DataFrame(records, columns=DATA_COLUMNS)
        st.download_button(
            "Download recent live sensor data",
            data=download_df.to_csv(index=False),
            file_name="live_rail_sensor_data.csv",
            mime="text/csv",
            key="download_live_data",
        )


live_monitor()

st.divider()
st.caption(
    "AI-Based Acoustic Wave Monitoring System | "
    "Atharva Rajendra Bhagwat | Roll No. 04 | "
    "Payal Jayprakash Kainge | Roll No. 10"
)

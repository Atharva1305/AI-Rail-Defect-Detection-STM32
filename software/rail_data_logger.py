
# Atharva Rajendra Bhagwat
# Roll No. 04
# AI-Based Acoustic Wave Monitoring System
# STM32 Serial Data Logger

import serial
import csv
import time
from datetime import datetime

PORT = "COM6"
BAUD_RATE = 115200
OUTPUT_FILE = "rail_sensor_data.csv"

print("Connecting to STM32...")

stm32 = None
count = 0

try:
    stm32 = serial.Serial(PORT, BAUD_RATE, timeout=2)
    time.sleep(2)

    print("STM32 connected successfully!")
    print("Receiving sensor data...")
    print("Press CTRL+C to stop logging.\n")

    with open(OUTPUT_FILE, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Timestamp",
            "Sample_Number",
            "MPU1_AX", "MPU1_AY", "MPU1_AZ",
            "MPU2_AX", "MPU2_AY", "MPU2_AZ"
        ])

        while True:
            line = stm32.readline().decode(
                "utf-8", errors="ignore"
            ).strip()

            if not line:
                continue

            print(line)

            values = line.split(",")

            # Expected format:
            # Sample_Number, MPU1_AX, MPU1_AY, MPU1_AZ,
            # MPU2_AX, MPU2_AY, MPU2_AZ

            if len(values) == 7:
                try:
                    sample_number = int(values[0].strip())

                    sensor_values = [
                        float(v.strip()) for v in values[1:]
                    ]

                    writer.writerow([
                        datetime.now().isoformat(),
                        sample_number,
                        *sensor_values
                    ])

                    file.flush()
                    count += 1

                except ValueError:
                    print("Skipping invalid sensor data")

except serial.SerialException as error:
    print("Serial connection error:", error)

except KeyboardInterrupt:
    print("\nLogging stopped by user.")

finally:
    if stm32 is not None and stm32.is_open:
        stm32.close()

    print("Logger stopped.")
    print("Total valid samples saved:", count)
    print("Saved data to:", OUTPUT_FILE)

# ============================================================
# waste_classifier.py
# Smart Waste Segregator — Laptop-side AI Classification Script
#
# Dependencies:
#   pip install tensorflow opencv-python pyserial numpy
#
# Usage:
#   1. Place keras_model.h5 and labels.txt in the same folder.
#   2. Update SERIAL_PORT below to match your system:
#        Windows  → 'COM3'  (check Device Manager)
#        Linux    → '/dev/ttyUSB0' or '/dev/ttyACM0'
#        macOS    → '/dev/cu.usbserial-XXXX'
#   3. Run:  python waste_classifier.py
# ============================================================

import cv2
import numpy as np
import serial
import time
import sys
import os

# ── Suppress TensorFlow startup noise ───────────────────────
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf

# ============================================================
# CONFIGURATION — Edit these values to match your setup
# ============================================================
SERIAL_PORT   = "COM3"        # ← Change to your ESP32 port
BAUD_RATE     = 115200        # Must match ESP32 sketch
MODEL_PATH    = "keras_model.h5"
LABELS_PATH   = "labels.txt"
CAMERA_INDEX  = 0             # 0 = built-in webcam; try 1 if wrong camera

# Classification tuning
CONFIDENCE_THRESHOLD = 0.80   # Only send a command if confidence > 80%
COMMAND_COOLDOWN_SEC = 4.0    # Seconds to wait before sending another command
                               # (gives the servo time to move and return)

# Teachable Machine image size (do NOT change — model expects 224×224)
IMG_SIZE = 224

# ============================================================
# STEP 1 — Load the Teachable Machine model and labels
# ============================================================
print("[INFO] Loading Teachable Machine model...")
try:
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    print(f"[INFO] Model loaded from '{MODEL_PATH}'")
except Exception as e:
    print(f"[ERROR] Could not load model: {e}")
    print("[HINT] Make sure 'keras_model.h5' is in the same folder as this script.")
    sys.exit(1)

print("[INFO] Loading labels...")
try:
    with open(LABELS_PATH, "r") as f:
        # Labels file format: "0 Recyclable\n1 Non-Recyclable\n"
        # We strip the leading index number if present.
        labels = []
        for line in f.readlines():
            parts = line.strip().split(" ", 1)
            labels.append(parts[1] if len(parts) == 2 else parts[0])
    print(f"[INFO] Labels loaded: {labels}")
except Exception as e:
    print(f"[ERROR] Could not load labels: {e}")
    sys.exit(1)

# Map label names to serial commands sent to the ESP32.
# IMPORTANT: Adjust these strings to EXACTLY match your labels.txt class names.
LABEL_COMMAND_MAP = {
    "Recyclable":     "1",   # Sends '1' → opens Servo A lid
    "Non-Recyclable": "2",   # Sends '2' → opens Servo B lid
}

# ============================================================
# STEP 2 — Open the serial connection to the ESP32
# ============================================================
ser = None   # We keep ser as None if connection fails (graceful degradation)

print(f"[INFO] Connecting to ESP32 on {SERIAL_PORT} at {BAUD_RATE} baud...")
try:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    time.sleep(2)   # Wait for ESP32 to finish its boot sequence / reset
    print(f"[INFO] Serial connection established on {SERIAL_PORT}")
except serial.SerialException as e:
    print(f"[WARNING] Could not open serial port '{SERIAL_PORT}': {e}")
    print("[WARNING] Running in DISPLAY-ONLY mode — no commands will be sent.")
    print("[HINT] Check the port name and make sure the ESP32 is connected.")

# ============================================================
# STEP 3 — Open the webcam
# ============================================================
print(f"[INFO] Opening webcam (index {CAMERA_INDEX})...")
cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print(f"[ERROR] Cannot open camera at index {CAMERA_INDEX}.")
    if ser:
        ser.close()
    sys.exit(1)

print("[INFO] Camera opened. Press 'Q' to quit.")

# ============================================================
# STEP 4 — Helper: preprocess a frame for the model
# ============================================================
def preprocess_frame(frame):
    """
    Resize and normalize a BGR OpenCV frame into the format
    expected by a Google Teachable Machine Keras model.

    Teachable Machine normalizes to [-1, 1] using (pixel/127.5) - 1.
    """
    # Resize to 224×224 (model input size)
    resized = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))

    # Convert BGR (OpenCV default) to RGB (model expects RGB)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    # Normalize to [-1, 1] — Teachable Machine's exact normalization
    normalized = (rgb.astype(np.float32) / 127.5) - 1.0

    # Add batch dimension: shape becomes (1, 224, 224, 3)
    return np.expand_dims(normalized, axis=0)

# ============================================================
# STEP 5 — Helper: draw the overlay on the live frame
# ============================================================
def draw_overlay(frame, label, confidence, command_sent):
    """
    Draw a semi-transparent label box and confidence bar
    on the bottom portion of the frame.
    """
    h, w = frame.shape[:2]

    # ── Background pill for text ─────────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 80), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # ── Classification label ─────────────────────────────────
    color = (0, 220, 80) if label == "Recyclable" else (0, 80, 220)
    cv2.putText(
        frame,
        f"{label}  {confidence * 100:.1f}%",
        (16, h - 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        color,
        2,
        cv2.LINE_AA,
    )

    # ── Confidence bar ───────────────────────────────────────
    bar_x, bar_y, bar_h = 16, h - 24, 10
    bar_max_w = w - 32
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_max_w, bar_y + bar_h), (60, 60, 60), -1)
    filled_w = int(bar_max_w * confidence)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled_w, bar_y + bar_h), color, -1)

    # ── Threshold line ───────────────────────────────────────
    threshold_x = bar_x + int(bar_max_w * CONFIDENCE_THRESHOLD)
    cv2.line(frame, (threshold_x, bar_y - 4), (threshold_x, bar_y + bar_h + 4), (255, 255, 0), 2)

    # ── "SENT" indicator ────────────────────────────────────
    if command_sent:
        cv2.putText(
            frame,
            "CMD SENT",
            (w - 140, h - 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 215, 0),
            2,
            cv2.LINE_AA,
        )

    # ── Top-left status bar ──────────────────────────────────
    serial_status = f"Serial: {SERIAL_PORT}" if ser and ser.is_open else "Serial: DISCONNECTED"
    cv2.putText(frame, serial_status, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
    cv2.putText(frame, "Press Q to quit", (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    return frame

# ============================================================
# STEP 6 — Main classification loop
# ============================================================
last_command_time = 0.0   # Timestamp of the last serial command sent
command_sent_flash = False  # Flash the "CMD SENT" text briefly

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to grab frame from camera. Exiting.")
            break

        # ── Preprocess and run the model ─────────────────────
        input_data = preprocess_frame(frame)
        predictions = model.predict(input_data, verbose=0)[0]  # Shape: (num_classes,)

        # ── Find the top prediction ──────────────────────────
        top_index = int(np.argmax(predictions))
        top_label = labels[top_index]
        top_confidence = float(predictions[top_index])

        # ── Decide whether to send a serial command ──────────
        now = time.time()
        cooldown_elapsed = (now - last_command_time) >= COMMAND_COOLDOWN_SEC
        above_threshold = top_confidence >= CONFIDENCE_THRESHOLD
        has_command = top_label in LABEL_COMMAND_MAP
        serial_ready = ser is not None and ser.is_open

        command_sent_flash = False  # Reset flash each frame

        if above_threshold and has_command and cooldown_elapsed:
            command = LABEL_COMMAND_MAP[top_label]
            if serial_ready:
                # Send the single-character command followed by a newline
                # so the ESP32 Serial.readStringUntil('\n') works correctly.
                ser.write((command + "\n").encode("utf-8"))
                ser.flush()
                print(
                    f"[SENT] Command '{command}' for '{top_label}' "
                    f"(confidence: {top_confidence * 100:.1f}%)"
                )
            else:
                print(
                    f"[SIMULATED] Would send '{command}' for '{top_label}' "
                    f"(serial not connected)"
                )
            last_command_time = now
            command_sent_flash = True

        # ── Draw overlay and show frame ───────────────────────
        annotated = draw_overlay(frame, top_label, top_confidence, command_sent_flash)
        cv2.imshow("Smart Waste Segregator", annotated)

        # ── Exit on Q key ────────────────────────────────────
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[INFO] 'Q' pressed — shutting down.")
            break

except KeyboardInterrupt:
    print("\n[INFO] Interrupted by user.")

finally:
    # ── Graceful cleanup ─────────────────────────────────────
    print("[INFO] Releasing camera...")
    cap.release()
    cv2.destroyAllWindows()

    if ser and ser.is_open:
        print(f"[INFO] Closing serial port {SERIAL_PORT}...")
        ser.close()

    print("[INFO] Shutdown complete.")
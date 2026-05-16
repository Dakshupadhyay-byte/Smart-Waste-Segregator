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

import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'
import cv2
import numpy as np
import serial
import time
import sys

# ── Suppress TensorFlow startup noise ───────────────────────
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf

# ============================================================
# CONFIGURATION — Edit these values to match your setup
# ============================================================
SERIAL_PORT   = "COM5"        # ← Change to your ESP32 port
BAUD_RATE     = 115200        # Must match ESP32 sketch
MODEL_PATH    = "keras_model.h5"
LABELS_PATH   = "labels.txt"
CAMERA_INDEX  = 0             # 0 = built-in webcam; try 1 if wrong camera

# Classification tuning
COMMAND_COOLDOWN_SEC = 6.0  # Gives the servo 6 seconds to finish moving before accepting a new item
CONFIDENCE_THRESHOLD = 0.92 # Slightly raise this to prevent accidental triggers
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

cv2.namedWindow("Smart Waste Segregator", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Smart Waste Segregator", 800, 600)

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
    Draw an advanced, professional AI overlay for the Waste Segregator.
    """
    h, w = frame.shape[:2]

    # ── 1. TECH HUD: CENTER RETICLE (NEW) ────────────────────
    # This makes it look like the AI is 'targeting' the waste
    cx, cy = w // 2, h // 2
    r_color = (180, 180, 180) # Grey color for the reticle
    cv2.line(frame, (cx - 20, cy), (cx + 20, cy), r_color, 1)
    cv2.line(frame, (cx, cy - 20), (cx, cy + 20), r_color, 1)
    # Target corners
    cv2.line(frame, (100, 100), (130, 100), r_color, 2)
    cv2.line(frame, (100, 100), (100, 130), r_color, 2)
    cv2.line(frame, (w-100, 100), (w-130, 100), r_color, 2)
    cv2.line(frame, (w-100, 100), (w-100, 130), r_color, 2)

    # ── 2. SEMI-TRANSPARENT BACKGROUND ────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 100), (w, h), (30, 30, 30), -1) # Slightly taller background
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # ── 3. DYNAMIC COLORING (REFINED) ─────────────────────────
    # Bright Green for Recyclable, Bright Red for Non-Recyclable, Yellow if uncertain
    if confidence < CONFIDENCE_THRESHOLD:
        color = (0, 255, 255) # Yellow (Scanning...)
        display_label = "SCANNING..."
    else:
        color = (0, 255, 0) if label == "Recyclable" else (0, 0, 255)
        display_label = label

    # ── 4. MAIN CLASSIFICATION TEXT ──────────────────────────
    cv2.putText(
        frame,
        f"{display_label} {confidence * 100:.1f}%",
        (20, h - 55),
        cv2.FONT_HERSHEY_DUPLEX, # Using a slightly more modern font
        1.0,
        color,
        2,
        cv2.LINE_AA,
    )

    # ── 5. CONFIDENCE BAR (ANIMATED FEEL) ─────────────────────
    bar_x, bar_y, bar_h = 20, h - 30, 12
    bar_max_w = w - 40
    # Background of the bar
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_max_w, bar_y + bar_h), (60, 60, 60), -1)
    # Filled part
    filled_w = int(bar_max_w * confidence)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled_w, bar_y + bar_h), color, -1)
    
    # ── 6. THRESHOLD MARKER ──────────────────────────────────
    threshold_x = bar_x + int(bar_max_w * CONFIDENCE_THRESHOLD)
    cv2.line(frame, (threshold_x, bar_y - 5), (threshold_x, bar_y + bar_h + 5), (255, 255, 255), 2)

    # ── 7. "COMMAND SENT" GLOW (NEW) ────────────────────────
    if command_sent:
        # Drawing a background glow behind the text
        cv2.rectangle(frame, (w - 200, h - 85), (w - 20, h - 45), (0, 165, 255), -1) 
        cv2.putText(
            frame,
            "SERVO ACTIVE",
            (w - 185, h - 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # ── 8. TOP STATUS PANEL (CLEANER) ────────────────────────
    cv2.rectangle(frame, (0, 0), (w, 35), (20, 20, 20), -1) # Header bar
    status_text = f"SYS ACTIVE | PORT: {SERIAL_PORT if ser and ser.is_open else 'ERROR'}"
    cv2.putText(frame, status_text, (15, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, "v1.0-PRO", (w - 80, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)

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
                # ── 1. SEND COMMAND ──
                ser.write((command + "\n").encode("utf-8"))
                ser.flush()
                print(f"\n>>> [PYTHON SIGNAL]: Sent '{command}' for '{top_label}'")

                # ── 2. DEBUG: READ FEEDBACK FROM MOTOR ──
                # Give the ESP32 a tiny moment to process and reply
                time.sleep(0.1) 
                if ser.in_waiting > 0:
                    # Read the message the ESP32 sends back
                    esp_msg = ser.readline().decode("utf-8").strip()
                    print(f">>> [ESP32 FEEDBACK]: {esp_msg}")
            else:
                print(f"[SIMULATED] Would send '{command}' for '{top_label}' (serial not connected)")
            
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
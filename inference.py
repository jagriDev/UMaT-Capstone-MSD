"""
MSD Detection System - Raspberry Pi offline inference.

Model contract (see MSD_train_v2.ipynb):
    input   : [1, 224, 224, 3] float32, raw RGB 0-255
    output  : softmax over the classes listed in labels.txt

Normalization is INSIDE the exported model. Do not divide by 255 here.

Usage:
    python3 inference.py --preview    camera check, no model or GPIO
    python3 inference.py              full system
"""

import os
import sys
import csv
from datetime import datetime

import cv2
import numpy as np
import tensorflow as tf

from gpio_controller import GPIOController
from camera_handler import CameraHandler


# ==========================================================
# Configuration
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "msd_model.tflite")
LABELS_PATH = os.path.join(BASE_DIR, "labels.txt")

LOG_DIR = os.path.join(BASE_DIR, "logs")
LOG_CSV = os.path.join(LOG_DIR, "scan_log.csv")

CONFIDENCE_THRESHOLD = 0.85
GREEN_THRESHOLD = 0.25

IMG_SIZE = 224


# ==========================================================
# Preprocessing
# ==========================================================

def preprocess(image):
    """Resize an RGB frame for the model.

    No normalization. The exported model contains a Rescaling
    layer that converts 0-255 to the range MobileNetV3 expects.
    Dividing by 255 here would feed it near-black images.
    """

    img = cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_AREA
    )

    img = img.astype(np.float32)

    return np.expand_dims(img, axis=0)


# ==========================================================
# Load Labels
# ==========================================================

def load_labels(path):

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Labels file missing: {path}"
        )

    with open(path, "r") as file:
        labels = [
            line.strip()
            for line in file.readlines()
            if line.strip()
        ]

    if not labels:
        raise ValueError(
            f"Labels file is empty: {path}"
        )

    if not any(l.lower() == "healthy" for l in labels):
        raise ValueError(
            "No label named 'healthy' found. "
            f"Labels are: {labels}. "
            "The healthy LED will never trigger."
        )

    print("Labels loaded:")
    for i, label in enumerate(labels):
        print(f"  {i} -> {label}")

    return labels


# ==========================================================
# Load TensorFlow Lite Model
# ==========================================================

def load_model(path, labels):

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model missing: {path}"
        )

    interpreter = tf.lite.Interpreter(
        model_path=path
    )

    interpreter.allocate_tensors()

    input_details = (
        interpreter.get_input_details()
    )

    output_details = (
        interpreter.get_output_details()
    )

    inp = input_details[0]
    out = output_details[0]

    print("Model loaded successfully")
    print("  input :", inp["shape"], inp["dtype"].__name__)
    print("  output:", out["shape"], out["dtype"].__name__)

    # ---- Contract checks ----
    # These catch a mismatched model file at startup rather
    # than letting it silently return garbage predictions.

    if inp["dtype"] != np.float32:
        raise ValueError(
            f"Model expects {inp['dtype'].__name__} input, "
            "but this code feeds float32. "
            "Export with dynamic-range quantization, not full int8."
        )

    _, h, w, c = inp["shape"]

    if (h, w, c) != (IMG_SIZE, IMG_SIZE, 3):
        raise ValueError(
            f"Model wants {h}x{w}x{c}, "
            f"but IMG_SIZE is {IMG_SIZE}. Update IMG_SIZE."
        )

    n_out = int(out["shape"][-1])

    if n_out != len(labels):
        raise ValueError(
            f"Model outputs {n_out} classes but labels.txt "
            f"has {len(labels)}. These files do not match - "
            "re-copy both from the same training run."
        )

    return (
        interpreter,
        input_details,
        output_details
    )


# ==========================================================
# Inference
# ==========================================================

def run_inference(
        interpreter,
        input_details,
        output_details,
        image):

    interpreter.set_tensor(
        input_details[0]["index"],
        image
    )

    interpreter.invoke()

    output = interpreter.get_tensor(
        output_details[0]["index"]
    )

    output = np.squeeze(output)

    class_index = int(
        np.argmax(output)
    )

    confidence = float(
        np.max(output)
    )

    return class_index, confidence, output


# ==========================================================
# Leaf Detection
# ==========================================================

def compute_green_ratio(image):
    """Fraction of green pixels in an RGB image."""

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2HSV
    )

    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])

    mask = cv2.inRange(
        hsv,
        lower_green,
        upper_green
    )

    return np.sum(mask > 0) / mask.size


def is_maize_leaf(image, threshold=GREEN_THRESHOLD):

    green_ratio = compute_green_ratio(image)

    print(f"Green ratio: {green_ratio:.2f}")

    return green_ratio >= threshold


# ==========================================================
# Logging
# ==========================================================

def log_result(
        timestamp,
        label,
        confidence,
        image_path,
        green_ratio=None,
        all_scores=None):

    os.makedirs(LOG_DIR, exist_ok=True)

    exists = os.path.isfile(LOG_CSV)

    with open(LOG_CSV, "a", newline="") as file:

        writer = csv.writer(file)

        if not exists:
            writer.writerow([
                "Timestamp",
                "Result",
                "Confidence (%)",
                "Green Ratio",
                "All Scores",
                "Image",
            ])

        writer.writerow([
            timestamp,
            label,
            f"{confidence*100:.2f}",
            f"{green_ratio:.3f}" if green_ratio is not None else "",
            (
                " ".join(f"{s:.3f}" for s in all_scores)
                if all_scores is not None else ""
            ),
            image_path,
        ])


# ==========================================================
# Live Preview Mode
# ==========================================================

def live_preview():
    """Camera check with a green-ratio overlay.

    Needs no model, labels, GPIO or button.
    Press 'q' in the window to quit.
    """

    print("=" * 50)
    print(" MSD Detection System")
    print(" Live Camera Preview")
    print("=" * 50)
    print("Press 'q' in the preview window to quit")

    camera = None

    try:

        camera = CameraHandler()

        while True:

            frame = camera.picam2.capture_array()

            display = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            green_ratio = compute_green_ratio(frame)

            if green_ratio >= GREEN_THRESHOLD:
                colour = (0, 200, 0)
                status = "Leaf detected"
            else:
                colour = (0, 0, 200)
                status = "No leaf"

            cv2.putText(
                display,
                f"Green: {green_ratio:.2f} | {status}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                colour,
                2
            )

            # Show the crop the model will actually see
            h, w = display.shape[:2]
            side = min(h, w)
            x0 = (w - side) // 2
            y0 = (h - side) // 2

            cv2.rectangle(
                display,
                (x0, y0),
                (x0 + side, y0 + side),
                (200, 200, 200),
                1
            )

            cv2.imshow("MSD Camera Preview", display)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("\nPreview stopped")

    except Exception as e:
        print("PREVIEW ERROR:", e)

    finally:

        cv2.destroyAllWindows()

        if camera:
            camera.stop()

        print("Preview closed")


# ==========================================================
# Main Program
# ==========================================================

def main():

    print("=" * 50)
    print(" MSD Detection System")
    print(" Raspberry Pi Offline Mode")
    print("=" * 50)

    gpio = None
    camera = None

    scans = 0

    try:

        labels = load_labels(LABELS_PATH)

        (
            interpreter,
            input_details,
            output_details
        ) = load_model(MODEL_PATH, labels)

        gpio = GPIOController()

        camera = CameraHandler()

        gpio.indicate_ready()

        print("\nSystem ready. Press button.")

        while True:

            gpio.wait_for_button()

            scans += 1

            timestamp = datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )

            print(f"\nScan {scans}")

            image = camera.capture()

            green_ratio = compute_green_ratio(image)

            print(f"Green ratio: {green_ratio:.2f}")

            if green_ratio < GREEN_THRESHOLD:

                print("No maize leaf detected")

                gpio.indicate_uncertain()

                filename = camera.save_image(
                    image,
                    "no_leaf",
                    0,
                    LOG_DIR
                )

                log_result(
                    timestamp,
                    "Not maize leaf",
                    0,
                    filename,
                    green_ratio
                )

                continue

            processed = preprocess(image)

            idx, confidence, scores = run_inference(
                interpreter,
                input_details,
                output_details,
                processed
            )

            label = labels[idx]

            print(
                f"Prediction: {label}  "
                f"({confidence*100:.1f}%)"
            )

            print(
                "  scores:",
                ", ".join(
                    f"{name}={score:.3f}"
                    for name, score in zip(labels, scores)
                )
            )

            if confidence >= CONFIDENCE_THRESHOLD:

                result = label

                if label.lower() == "healthy":
                    print("  -> HEALTHY")
                    gpio.indicate_healthy()
                else:
                    print("  -> DISEASED")
                    gpio.indicate_msd()

            else:

                result = "Uncertain"

                print(
                    f"  -> UNCERTAIN "
                    f"(below {CONFIDENCE_THRESHOLD:.2f})"
                )

                gpio.indicate_uncertain()

            image_path = camera.save_image(
                image,
                result,
                confidence,
                LOG_DIR
            )

            log_result(
                timestamp,
                result,
                confidence,
                image_path,
                green_ratio,
                scores
            )

    except KeyboardInterrupt:
        print("\nShutdown requested")

    except FileNotFoundError as e:
        print("SETUP ERROR:", e)
        print("Copy msd_model.tflite and labels.txt "
              "into the same folder as this script.")

    except ValueError as e:
        print("MODEL MISMATCH:", e)

    except Exception as e:
        print("SYSTEM ERROR:", e)

    finally:

        if camera:
            camera.stop()

        if gpio:
            gpio.cleanup()

        print(f"\nScans completed: {scans}")


if __name__ == "__main__":

    if "--preview" in sys.argv:
        live_preview()
    else:
        main()
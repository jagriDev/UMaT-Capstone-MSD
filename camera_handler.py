"""
Camera handler for the MSD Detection System.

Wraps Picamera2 and guarantees that capture() returns a genuine RGB
array, which matters because the model was trained on RGB images and
the green-ratio leaf check converts with COLOR_RGB2HSV.

Channel order warning
---------------------
Picamera2 names formats after 32-bit word order, so the numpy array
is the reverse of the format name: "RGB888" normally yields BGR in
memory. Getting this wrong is close to invisible on maize, because
swapping red and blue leaves the green channel alone and a healthy
leaf still looks green. It shows up instead as degraded accuracy on
the yellow chlorotic streaking that MSD actually presents with.

Verify it once on your hardware:

    python3 camera_handler.py --check-colour

then set SWAP_CHANNELS below to whatever that tells you.

Other modes:

    python3 camera_handler.py --test     capture and save one frame
"""

import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np

from picamera2 import Picamera2


# Configuration

# Resolution the sensor is configured for. Larger than the
# model input so framing is comfortable and saved evidence
# photos stay useful; inference.py resizes to 224 itself.
CAPTURE_WIDTH = 1280
CAPTURE_HEIGHT = 720

# Picamera2 format string. Leave as RGB888 and control the
# actual ordering with SWAP_CHANNELS below.
PIXEL_FORMAT = "RGB888"

# True  -> reverse the channels after capture (usual case)
# False -> the driver already returns RGB
# Confirm with --check-colour before trusting either.
SWAP_CHANNELS = True

# Let auto exposure and white balance settle before the
# first capture. Frames taken too early are darker and
# colour-shifted, which is enough to change a prediction.
WARMUP_SECONDS = 2.0

# Saved evidence images. Full resolution JPEGs fill an SD
# card quickly at a few MB each, so downscale on save.
SAVE_MAX_WIDTH = 640
SAVE_JPEG_QUALITY = 85

# Stop saving once the card gets tight, rather than letting
# a full filesystem corrupt the running system.
MIN_FREE_MB = 200


# Handler

class CameraHandler:
    """Picamera2 wrapper returning RGB frames."""

    def __init__(
            self,
            width=CAPTURE_WIDTH,
            height=CAPTURE_HEIGHT,
            warmup=WARMUP_SECONDS):

        self.width = width
        self.height = height

        self.picam2 = Picamera2()

        config = self.picam2.create_preview_configuration(
            main={
                "size": (width, height),
                "format": PIXEL_FORMAT,
            }
        )

        self.picam2.configure(config)

        self.picam2.start()

        # Continuous autofocus where the module supports it.
        # Camera Module 1 and 2 have fixed focus and will
        # raise here, which is harmless.
        try:
            self.picam2.set_controls({"AfMode": 2})
        except Exception:
            pass

        if warmup:
            time.sleep(warmup)

        print(f"Camera started at {width}x{height}")
        print(f"  channel swap: {SWAP_CHANNELS}")

    # Capture
    

    def _to_rgb(self, frame):
        """Normalise raw driver output to true RGB."""

        # Drop an alpha channel if the format carries one
        if frame.ndim == 3 and frame.shape[2] == 4:
            frame = frame[:, :, :3]

        if SWAP_CHANNELS:
            frame = frame[:, :, ::-1]

        return np.ascontiguousarray(frame)

    def capture(self):
        """Return a single frame as an RGB numpy array."""

        frame = self.picam2.capture_array()

        return self._to_rgb(frame)

    def capture_raw(self):
        """Frame exactly as the driver gives it, no correction.

        Only useful for diagnosing channel order.
        """

        return self.picam2.capture_array()

    # Saving

    def _free_mb(self, path):
        """Free space in MB on the filesystem holding path."""

        stat = os.statvfs(path)

        return (stat.f_bavail * stat.f_frsize) / (1024 * 1024)

    def save_image(
            self,
            image,
            label,
            confidence,
            directory):
        """Write an RGB frame to disk as JPEG.

        Returns the path written, or an empty string if the
        write was skipped. Never raises: losing an evidence
        photo must not take down a running scan loop.
        """

        try:

            os.makedirs(directory, exist_ok=True)

            free = self._free_mb(directory)

            if free < MIN_FREE_MB:
                print(
                    f"  disk low ({free:.0f} MB free), "
                    "image not saved"
                )
                return ""

            safe_label = "".join(
                c if c.isalnum() else "_"
                for c in str(label)
            ).strip("_").lower() or "unknown"

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            try:
                conf_pct = int(round(float(confidence) * 100))
            except (TypeError, ValueError):
                conf_pct = 0

            filename = f"{stamp}_{safe_label}_{conf_pct:03d}.jpg"

            path = os.path.join(directory, filename)

            out = image

            # Downscale so a long field session does not
            # fill the card
            if out.shape[1] > SAVE_MAX_WIDTH:
                scale = SAVE_MAX_WIDTH / out.shape[1]
                out = cv2.resize(
                    out,
                    (
                        SAVE_MAX_WIDTH,
                        int(out.shape[0] * scale)
                    ),
                    interpolation=cv2.INTER_AREA
                )

            # cv2 writes BGR, and out is RGB
            bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

            cv2.imwrite(
                path,
                bgr,
                [int(cv2.IMWRITE_JPEG_QUALITY), SAVE_JPEG_QUALITY]
            )

            return path

        except Exception as e:

            print("  image save failed:", e)

            return ""

    # Teardown
  

    def stop(self):
        """Release the camera. Safe to call more than once."""

        try:
            self.picam2.stop()
        except Exception:
            pass

        try:
            self.picam2.close()
        except Exception:
            pass

        print("Camera stopped")



# Colour Order Check


def check_colour():
    """Work out whether SWAP_CHANNELS should be True or False.

    Point the camera at something strongly and unambiguously
    RED. A red object is the right test because red and blue
    are the two channels that get exchanged; anything green
    looks identical either way and tells you nothing.
    """

    print("=" * 55)
    print(" Channel order check")
    print("=" * 55)
    print()
    print("Fill the frame with something clearly RED.")
    print("A ripe tomato, a red cloth, a red book cover.")
    print("Avoid green objects: they look the same either way.")
    print()
    input("Press Enter when the red object fills the frame ...")

    cam = CameraHandler(warmup=3.0)

    try:

        raw = cam.capture_raw()

        if raw.ndim == 3 and raw.shape[2] == 4:
            raw = raw[:, :, :3]

        # Sample the middle of the frame
        h, w = raw.shape[:2]
        patch = raw[
            h // 3: 2 * h // 3,
            w // 3: 2 * w // 3
        ]

        means = patch.reshape(-1, 3).mean(axis=0)

        print()
        print("Mean values of the raw array, by channel index:")
        print(f"  channel 0: {means[0]:6.1f}")
        print(f"  channel 1: {means[1]:6.1f}")
        print(f"  channel 2: {means[2]:6.1f}")
        print()

        dominant = int(np.argmax(means))

        spread = means.max() - means.min()

        if spread < 20:
            print("Channels are too similar to judge.")
            print("The object may not be red enough, or the")
            print("frame may be over or under exposed.")
            print("Try again with a stronger red and good light.")
            return

        if dominant == 0:
            print("Channel 0 is strongest, so the array is RGB.")
            print()
            print("  Set SWAP_CHANNELS = False")

        elif dominant == 2:
            print("Channel 2 is strongest, so the array is BGR.")
            print("This is the usual Picamera2 behaviour.")
            print()
            print("  Set SWAP_CHANNELS = True")

        else:
            print("Green dominates, which means the test object")
            print("was not red. Repeat with a red object.")
            return

        # Save both interpretations so the result can be
        # confirmed by eye as well as by number
        cv2.imwrite(
            "colour_as_rgb.jpg",
            cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)
        )

        cv2.imwrite(
            "colour_as_bgr.jpg",
            raw
        )

        print()
        print("Wrote colour_as_rgb.jpg and colour_as_bgr.jpg.")
        print("Open both. Whichever shows the object as red")
        print("is the correct interpretation, and confirms")
        print("the recommendation above.")

    finally:
        cam.stop()


# Capture Test


def capture_test():
    """Grab one frame, report on it, and save it."""

    print("=" * 55)
    print(" Camera capture test")
    print("=" * 55)

    cam = None

    try:

        cam = CameraHandler()

        image = cam.capture()

        print()
        print("Frame captured")
        print(f"  shape : {image.shape}")
        print(f"  dtype : {image.dtype}")
        print(f"  range : {image.min()} to {image.max()}")

        if image.dtype != np.uint8:
            print("  WARNING: expected uint8")

        if image.max() < 40:
            print("  WARNING: very dark, check lighting or lens cap")

        if image.min() > 215:
            print("  WARNING: very bright, likely overexposed")

        means = image.reshape(-1, 3).mean(axis=0)
        print(
            f"  mean RGB: {means[0]:.0f}, "
            f"{means[1]:.0f}, {means[2]:.0f}"
        )

        # Same computation inference.py uses
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(
            hsv,
            np.array([35, 40, 40]),
            np.array([85, 255, 255])
        )
        green_ratio = np.sum(mask > 0) / mask.size

        print(f"  green ratio: {green_ratio:.3f}")
        print(
            "  leaf detected"
            if green_ratio >= 0.25
            else "  no leaf detected"
        )

        path = cam.save_image(image, "test", 1.0, ".")

        print()
        print(f"Saved to: {path}")
        print("Open it. If colours look wrong, run:")
        print("    python3 camera_handler.py --check-colour")

    except Exception as e:
        print("CAPTURE FAILED:", e)

    finally:
        if cam:
            cam.stop()


if __name__ == "__main__":

    if "--check-colour" in sys.argv or "--check-color" in sys.argv:
        check_colour()
    elif "--test" in sys.argv:
        capture_test()
    else:
        print(__doc__)
        print("Modes:")
        print("    python3 camera_handler.py --check-colour")
        print("    python3 camera_handler.py --test")
import cv2
import time
from flask import Flask, Response

app = Flask(__name__)

# ============================================================
# CAMERA SETTINGS
# ============================================================

CAMERA_INDEX = 1

REQUESTED_WIDTH = 1280
REQUESTED_HEIGHT = 720


# ============================================================
# CAMERA STREAM
# ============================================================

def generate_frames():

    print("\n========================================")
    print("       EXTERNAL WEBCAM TEST")
    print("========================================")

    # Try Microsoft Media Foundation
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_MSMF)

    if not cap.isOpened():
        print("[WARNING] MSMF could not open camera.")
        print("[INFO] Trying DirectShow...")

        cap.release()
        cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("[ERROR] Could not open camera.")
        return

    # Request resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, REQUESTED_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REQUESTED_HEIGHT)

    # Give the webcam a moment to initialise
    time.sleep(2)

    # Get actual resolution
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"[CAMERA] Requested: {REQUESTED_WIDTH}x{REQUESTED_HEIGHT}")
    print(f"[CAMERA] Actual:    {actual_width}x{actual_height}")
    print("[SUCCESS] Camera opened.")
    print("========================================\n")

    frame_count = 0

    while True:

        ret, frame = cap.read()

        frame_count += 1

        # ----------------------------------------------------
        # Check whether frame was received
        # ----------------------------------------------------

        if not ret or frame is None:

            print("[ERROR] Camera returned an invalid frame.")

            time.sleep(0.1)

            continue

        # ----------------------------------------------------
        # Check frame pixel values
        # ----------------------------------------------------

        if frame_count % 30 == 0:

            print(
                f"[FRAME] "
                f"shape={frame.shape} | "
                f"min={frame.min()} | "
                f"max={frame.max()} | "
                f"mean={frame.mean():.2f}"
            )

        # ----------------------------------------------------
        # Display resolution on frame
        # ----------------------------------------------------

        cv2.putText(
            frame,
            f"{actual_width}x{actual_height}",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3
        )

        # ----------------------------------------------------
        # Display frame statistics
        # ----------------------------------------------------

        brightness = frame.mean()

        cv2.putText(
            frame,
            f"Brightness: {brightness:.1f}",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        # ----------------------------------------------------
        # If frame is completely black
        # ----------------------------------------------------

        if frame.max() == 0:

            cv2.putText(
                frame,
                "BLACK FRAME - CAMERA DATA ISSUE",
                (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        # ----------------------------------------------------
        # Encode frame as JPEG
        # ----------------------------------------------------

        success, buffer = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 90]
        )

        if not success:

            print("[ERROR] JPEG encoding failed.")

            continue

        frame_bytes = buffer.tobytes()

        # ----------------------------------------------------
        # MJPEG stream
        # ----------------------------------------------------

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame_bytes
            + b"\r\n"
        )

    cap.release()


# ============================================================
# WEB PAGE
# ============================================================

@app.route("/")
def index():

    return """
    <!DOCTYPE html>

    <html>

    <head>

        <title>External Webcam Test</title>

        <style>

            * {
                box-sizing: border-box;
            }

            body {
                margin: 0;
                padding: 20px;
                background: #111;
                color: white;
                font-family: Arial, sans-serif;
                text-align: center;
            }

            h1 {
                margin-bottom: 20px;
            }

            .camera-container {
                width: 90%;
                max-width: 1280px;
                margin: auto;
                background: black;
                border: 2px solid #333;
            }

            img {
                width: 100%;
                height: auto;
                display: block;
            }

            .info {
                margin-top: 20px;
                padding: 15px;
                background: #1e1e1e;
                border-radius: 8px;
            }

        </style>

    </head>

    <body>

        <h1>External Webcam Test</h1>

        <div class="camera-container">

            <img src="/video_feed">

        </div>

        <div class="info">

            <p>
                <strong>Requested Resolution:</strong>
                1280 × 720
            </p>

            <p>
                This test checks whether OpenCV is receiving
                actual image data from the external webcam.
            </p>

        </div>

    </body>

    </html>
    """


# ============================================================
# VIDEO FEED ROUTE
# ============================================================

@app.route("/video_feed")
def video_feed():

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    print("\nStarting webcam test...")
    print("Open your browser at:")
    print("http://127.0.0.1:5000")
    print()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True
    )
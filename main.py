
from ultralytics import YOLO
import cv2
import requests
import numpy as np
import time

# ==============================
# KONFIGURASI
# ==============================

MODEL_PATH = "yolov8n.pt"

# Ganti sesuai IP HP kamu
CAMERA_URL = "http://10.130.148.178:8080/shot.jpg"

CONFIDENCE = 0.5
IMAGE_SIZE = 320

# ==============================
# LOAD MODEL
# ==============================

print("Memuat YOLOv8...")
model = YOLO(MODEL_PATH)
print("Model siap!")

# ==============================
# KONEKSI IP WEBCAM
# ==============================

session = requests.Session()

print("Menghubungkan IP Webcam...")

# ==============================
# REAL-TIME DETECTION
# ==============================

print("Deteksi dimulai. Tekan Q untuk keluar.")

while True:
    try:
        start = time.time()

        response = session.get(
            CAMERA_URL,
            timeout=3
        )

        response.raise_for_status()

        image_array = np.frombuffer(
            response.content,
            dtype=np.uint8
        )

        frame = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if frame is None:
            continue

        # Deteksi YOLOv8
        results = model.predict(
            frame,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            verbose=False,
            device="cpu"
        )

        annotated_frame = results[0].plot()

        elapsed = time.time() - start
        fps = 1 / max(elapsed, 0.001)

        cv2.putText(
            annotated_frame,
            f"FPS: {fps:.1f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow(
            "YOLOv8 IP Webcam",
            annotated_frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    except requests.RequestException as e:
        print("Koneksi kamera bermasalah:", e)
        time.sleep(0.5)

session.close()
cv2.destroyAllWindows()

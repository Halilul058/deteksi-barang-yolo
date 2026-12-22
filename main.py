
from ultralytics import YOLO
import cv2
import time
from pathlib import Path

# ==============================
# KONFIGURASI
# ==============================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "best.pt"

CAMERA_INDEX = 0

CONFIDENCE = 0.15
IMAGE_SIZE = 416

# ==============================
# LOAD MODEL
# ==============================

print("Memuat YOLOv8...")

if not MODEL_PATH.exists():
    print("Error: File best.pt tidak ditemukan!")
    print("Pastikan best.pt berada di folder yang sama dengan main.py.")
    exit()

model = YOLO(str(MODEL_PATH))

print("Model siap!")
print("Daftar kelas:", model.names)

# ==============================
# KONEKSI WEBCAM
# ==============================

print("Membuka webcam laptop...")

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print("Error: Webcam tidak ditemukan atau sedang digunakan aplikasi lain.")
    exit()

# ==============================
# REAL-TIME DETECTION
# ==============================

print("Deteksi dimulai. Tekan Q untuk keluar.")

while True:

    start = time.time()

    ret, frame = cap.read()

    if not ret:
        print("Gagal membaca frame dari webcam.")
        break

    # Deteksi YOLOv8
    results = model.predict(
        source=frame,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE,
        verbose=False,
        device="cpu"
    )

    # Menampilkan bounding box dan label
    annotated_frame = results[0].plot()

    # Menghitung FPS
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

    # Menampilkan webcam
    cv2.imshow(
        "YOLOv8 - Deteksi 10 Kelas Barang",
        annotated_frame
    )

    # Tekan Q untuk keluar
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ==============================
# MENUTUP WEBCAM
# ==============================

cap.release()
cv2.destroyAllWindows()

print("Program deteksi selesai.")
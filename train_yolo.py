from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model.train(
    data="dataset_baru/data.yaml",
    epochs=5,
    imgsz=416,
    batch=8,
    workers=0,
    patience=5,
    name="train_10kelas",
    exist_ok=True
)

print("TRAINING SELESAI!")

import pandas as pd
from pathlib import Path

# Lokasi folder
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "dataset_baru"
ANNOTATION_DIR = DATA_DIR / "annotations"

CLASSES_FILE = ANNOTATION_DIR / "classes.csv"
TRAIN_FILE = ANNOTATION_DIR / "train.csv"
VALID_FILE = ANNOTATION_DIR / "validation.csv"

# 10 kelas target dan urutan ID YOLO
TARGET_CLASSES = {
    "Tas": ["Backpack", "Handbag", "Luggage and bags"],
    "Buku": ["Book"],
    "Botol": ["Bottle"],
    "Bolpen": ["Pen"],
    "Cup": ["Coffee cup", "Mug"],
    "Kacamata": ["Glasses", "Sunglasses"],
    "HP": ["Mobile phone"],
    "Laptop": ["Laptop"],
    "Mouse": ["Mouse"],
    "Jamtangan": ["Watch"]
}

# Membaca daftar kelas Open Images
classes = pd.read_csv(
    CLASSES_FILE,
    header=None,
    names=["LabelName", "DisplayName"]
)

classes["DisplayName"] = classes["DisplayName"].str.strip()

# Membuat pemetaan ID kelas sumber ke kelas target
label_mapping = {}

for class_id, (target_name, source_names) in enumerate(TARGET_CLASSES.items()):
    for source_name in source_names:
        matched = classes[
            classes["DisplayName"].str.lower() == source_name.lower()
        ]

        for label_name in matched["LabelName"]:
            label_mapping[label_name] = class_id

    print(f"Kelas {class_id}: {target_name}")

print("\nJumlah ID kelas sumber yang ditemukan:", len(label_mapping))

# Memproses CSV secara bertahap
def filter_annotations(input_file, output_file, image_list_file):
    first_chunk = True
    image_ids = set()
    total_rows = 0

    for chunk in pd.read_csv(input_file, chunksize=500000):
        filtered = chunk[
            chunk["LabelName"].isin(label_mapping)
        ].copy()

        if filtered.empty:
            continue

        filtered["class_id"] = filtered["LabelName"].map(label_mapping)

        filtered.to_csv(
            output_file,
            mode="w" if first_chunk else "a",
            index=False,
            header=first_chunk
        )

        first_chunk = False
        total_rows += len(filtered)
        image_ids.update(filtered["ImageID"].unique())

        print("Anotasi ditemukan:", total_rows)

    with open(image_list_file, "w", encoding="utf-8") as f:
        for image_id in sorted(image_ids):
            f.write(image_id + "\n")

    print("\nSelesai:", input_file)
    print("Total anotasi:", total_rows)
    print("Total gambar:", len(image_ids))


# Buat folder hasil
OUTPUT_DIR = DATA_DIR / "filtered"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Filter data training
filter_annotations(
    TRAIN_FILE,
    OUTPUT_DIR / "train_filtered.csv",
    OUTPUT_DIR / "train_images.txt"
)

# Filter data validation
filter_annotations(
    VALID_FILE,
    OUTPUT_DIR / "validation_filtered.csv",
    OUTPUT_DIR / "validation_images.txt"
)

print("\nSEMUA PROSES SELESAI!")

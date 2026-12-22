
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "dataset_baru"

# Lokasi gambar
TRAIN_IMAGES = DATA_DIR / "images" / "train"
VAL_IMAGES = DATA_DIR / "images" / "validation"

# Lokasi anotasi hasil seleksi
TRAIN_CSV = DATA_DIR / "image_lists" / "train_selected.csv"
VAL_CSV = DATA_DIR / "image_lists" / "validation_selected.csv"

# Lokasi output label YOLO
TRAIN_LABELS = DATA_DIR / "labels" / "train"
VAL_LABELS = DATA_DIR / "labels" / "validation"

TRAIN_LABELS.mkdir(parents=True, exist_ok=True)
VAL_LABELS.mkdir(parents=True, exist_ok=True)


def convert_labels(csv_file, image_dir, label_dir, split_name):

    print(f"\nMemproses {split_name}...")

    df = pd.read_csv(csv_file)

    image_extensions = {".jpg", ".jpeg", ".png"}
    image_files = [
        f for f in image_dir.iterdir()
        if f.is_file() and f.suffix.lower() in image_extensions
    ]

    available_ids = {f.stem for f in image_files}

    # Hanya gunakan anotasi untuk gambar yang berhasil diunduh
    df = df[df["ImageID"].isin(available_ids)].copy()

    # Kelompokkan anotasi berdasarkan gambar
    grouped = df.groupby("ImageID")

    total_boxes = 0

    for image_id in available_ids:

        label_path = label_dir / f"{image_id}.txt"
        lines = []

        if image_id in grouped.groups:
            annotations = grouped.get_group(image_id)

            for _, row in annotations.iterrows():

                class_id = int(row["class_id"])

                xmin = max(0.0, min(1.0, float(row["XMin"])))
                xmax = max(0.0, min(1.0, float(row["XMax"])))
                ymin = max(0.0, min(1.0, float(row["YMin"])))
                ymax = max(0.0, min(1.0, float(row["YMax"])))

                width = xmax - xmin
                height = ymax - ymin

                if width <= 0 or height <= 0:
                    continue

                x_center = (xmin + xmax) / 2
                y_center = (ymin + ymax) / 2

                lines.append(
                    f"{class_id} "
                    f"{x_center:.6f} "
                    f"{y_center:.6f} "
                    f"{width:.6f} "
                    f"{height:.6f}"
                )

        # Buat file label untuk setiap gambar
        label_path.write_text(
            "\n".join(lines),
            encoding="utf-8"
        )

        total_boxes += len(lines)

    print("Gambar ditemukan:", len(image_files))
    print("Anotasi digunakan:", total_boxes)
    print("Label dibuat:", len(image_files))


convert_labels(
    TRAIN_CSV,
    TRAIN_IMAGES,
    TRAIN_LABELS,
    "TRAIN"
)

convert_labels(
    VAL_CSV,
    VAL_IMAGES,
    VAL_LABELS,
    "VALIDATION"
)

print("\nKONVERSI YOLO SELESAI!")

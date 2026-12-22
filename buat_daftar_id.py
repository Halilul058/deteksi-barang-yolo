
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).parent
FILTERED_DIR = BASE_DIR / "dataset_baru" / "filtered"
OUTPUT_DIR = BASE_DIR / "dataset_baru" / "image_lists"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_PER_CLASS = 200

train = pd.read_csv(FILTERED_DIR / "train_filtered.csv")
val = pd.read_csv(FILTERED_DIR / "validation_filtered.csv")

nama_kelas = {
    0: "Tas",
    1: "Buku",
    2: "Botol",
    3: "Bolpen",
    4: "Cup",
    5: "Kacamata",
    6: "HP",
    7: "Laptop",
    8: "Mouse",
    9: "Jamtangan"
}

selected_ids = set()

for class_id, nama in nama_kelas.items():
    ids = train.loc[
        train["class_id"] == class_id, "ImageID"
    ].drop_duplicates()

    jumlah = min(TARGET_PER_CLASS, len(ids))
    selected = ids.sample(n=jumlah, random_state=42)

    selected_ids.update(selected.tolist())

    print(f"{nama}: {jumlah} gambar dipilih")

train_selected = train[
    train["ImageID"].isin(selected_ids)
]

val_selected = val.copy()

train_selected.to_csv(
    OUTPUT_DIR / "train_selected.csv", index=False
)

val_selected.to_csv(
    OUTPUT_DIR / "validation_selected.csv", index=False
)

with open(OUTPUT_DIR / "train.txt", "w") as f:
    for image_id in sorted(selected_ids):
        f.write(f"train/{image_id}\n")

with open(OUTPUT_DIR / "validation.txt", "w") as f:
    for image_id in sorted(val_selected["ImageID"].unique()):
        f.write(f"validation/{image_id}\n")

print("\nSELESAI!")
print("Total gambar Train:", len(selected_ids))
print("Total gambar Validation:",
      val_selected["ImageID"].nunique())

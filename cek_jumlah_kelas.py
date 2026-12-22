
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).parent
FILE = BASE_DIR / "dataset_baru" / "filtered" / "validation_filtered.csv"

df = pd.read_csv(FILE)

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

print("\nJUMLAH GAMBAR SETIAP KELAS\n")

for class_id, nama in nama_kelas.items():
    jumlah = df[df["class_id"] == class_id]["ImageID"].nunique()
    print(f"{class_id}. {nama}: {jumlah} gambar")

print("\nTotal gambar:", df["ImageID"].nunique())

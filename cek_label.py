
from pathlib import Path

BASE_DIR = Path(__file__).parent / "dataset_baru"

for split in ["train", "validation"]:
    folder = BASE_DIR / "labels" / split

    files = list(folder.glob("*.txt"))
    kosong = sum(f.stat().st_size == 0 for f in files)

    total = 0
    kelas = set()

    for file in files:
        with open(file, "r") as f:
            for line in f:
                data = line.split()
                if len(data) != 5:
                    continue

                kelas.add(int(data[0]))
                total += 1

    print(f"\n{split.upper()}")
    print("Jumlah file label:", len(files))
    print("Label kosong:", kosong)
    print("Total bounding box:", total)
    print("ID kelas ditemukan:", sorted(kelas))

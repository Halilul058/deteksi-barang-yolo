
# YOLOv8 Deteksi Barang Pribadi

Project deteksi objek menggunakan YOLOv8 dengan webcam secara real-time.

## Kelas Objek
1. Tas
2. Buku
3. Botol
4. Bolpen
5. Cup
6. Kacamata
7. HP
8. Laptop
9. Mouse
10. Jamtangan

## Persyaratan
- Python
- Webcam
- Library Python pada requirements.txt

## Instalasi

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Menjalankan Aplikasi

Pastikan file best.pt tersedia di folder utama.

```powershell
python main.py
```

Tekan Q pada jendela webcam untuk keluar.

## Model
Model best.pt merupakan hasil training YOLOv8
untuk mendeteksi 10 kelas barang pribadi.

import main
import matplotlib.pyplot as plt

gambar = main.imread("lemon.jpg")

if gambar is None:
    print("Gambar apel tidak ditemukan!")
    print("Pastikan file bernama 'lemon.jpg' berada di folder yang sama.")
    exit()

print("Gambar berhasil dibaca!")

tinggi, lebar, channel = gambar.shape

print("Lebar gambar :", lebar, "pixel")
print("Tinggi gambar :", tinggi, "pixel")
print("Jumlah channel :", channel)

gambar_rgb = main.cvtColor(gambar, main.COLOR_BGR2RGB)

grayscale = main.cvtColor(gambar, main.COLOR_BGR2GRAY)

plt.figure(figsize=(8, 6))

plt.imshow(gambar_rgb)
plt.title("Gambar Lemon")
plt.axis("off")

plt.show()

# Mengubah gambar jd warna abu
plt.figure(figsize=(8, 6))

plt.imshow(grayscale, cmap="gray")
plt.title("Gambar Lemon - Grayscale")
plt.axis("off")

plt.show()

main.imwrite("lemon_grayscale.jpg", grayscale)

print("Gambar grayscale berhasil disimpan sebagai lemon_grayscale.jpg")

# Mengubah ukuran gambar
gambar_resize = main.resize(gambar_rgb, (300, 200))

plt.figure(figsize=(8, 6))
plt.imshow(gambar_resize)
plt.title("Lemon Setelah Resize")
plt.axis("off")
plt.show()

# Gaussian Blur
blur = main.GaussianBlur(grayscale, (5, 5), 0)

plt.figure(figsize=(8,6))
plt.imshow(blur, cmap="gray")
plt.title("Lemon Setelah Gaussian Blur")
plt.axis("off")
plt.show()

# Thresholding

ret, threshold = main.threshold(
    blur,
    120,
    255,
    main.THRESH_BINARY
)

plt.figure(figsize=(8, 6))
plt.imshow(threshold, cmap="gray")
plt.title("Hasil Thresholding")
plt.axis("off")
plt.show()

# Deteksi tepi canny
edges = main.Canny(blur, 50, 150)

plt.figure(figsize=(8, 6))
plt.imshow(edges, cmap="gray")
plt.title("Deteksi Tepi Lemon - Canny")
plt.axis("off")
plt.show()

# Mencari Contour
contours, hierarchy = main.findContours(
    threshold,
    main.RETR_EXTERNAL,
    main.CHAIN_APPROX_SIMPLE
)

print("Jumlah objek/countour yang ditemukan:", len(contours))

# gambar contour
gambar_contour = gambar_rgb.copy()

main.drawContours(
    gambar_contour,
    contours,
    -1,
    (0, 255, 0),
    3
)

plt.figure(figsize=(8, 6))
plt.imshow(gambar_contour)
plt.title("Contour Lemon")
plt.axis("off")
plt.show()

# Bounding box

gambar_box = gambar_rgb.copy()

for contour in contours:
    # Menghitung luas objek
    luas = main.contourArea(contour)

    # Hanya mengambil objek yang cukup besar
    if luas > 500:

        x, y, w, h = main.boundingRect(contour)

        main.rectangle(
            gambar_box,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            3
        )

        print("Luas objek:", luas)
        print("Posisi X:", x)
        print("Posisi Y:", y)
        print("Lebar:", w)
        print("Tinggi:", h)

plt.figure(figsize=(8, 6))
plt.imshow(gambar_box)
plt.title("Bounding Box Lemon")
plt.axis("off")
plt.show()

# memberikan label
gambar_label = gambar_rgb.copy()

for contour in contours:
    # Menghitung luas objek
    luas = main.contourArea(contour)

    # Hanya mengambil objek yang cukup besar
    if luas > 500:

        x, y, w, h = main.boundingRect(contour)

        main.rectangle(
            gambar_box,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            3
        )

        # Memberikan label
        main.putText(
            gambar_label,
            "LEMON",
            (x, y - 10),
            main.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 0, 0),
            2
        )

plt.figure(figsize=(8, 6))
plt.imshow(gambar_label)
plt.title("Deteksi Objek Lemon")
plt.axis("off")
plt.show()
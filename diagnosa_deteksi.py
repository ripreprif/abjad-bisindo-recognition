# %% [markdown]
# # Diagnosa: kenapa hanya sebagian gambar yang terproses?
# Tujuan: (1) cari tahu penyebab gambar gagal, (2) selamatkan sebanyak mungkin, (3) buat ulang landmarks.csv.
# Letakkan file ini di folder utama proyek (sejajar dengan app.py), lalu jalankan cell satu per satu.

# %% 1. Siapkan
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd

import ai_core as ai

DATA_DIR = Path("data/raw/bisindo_dataset/Mendeley BISINDO")    # <- sesuaikan
CSV_BARU = Path("data/processed/landmarks.csv")
GAMBAR_OK = {".jpg", ".jpeg", ".png"}

detektor = ai.buat_detektor(0.3)

# %% 2. Pisahkan dua penyebab gagal: file tidak terbaca vs tangan tidak terdeteksi
tidak_terbaca, tidak_terdeteksi, total = [], [], 0

for folder in sorted(DATA_DIR.iterdir()):
    if not folder.is_dir():
        continue
    for file in folder.iterdir():
        if file.suffix.lower() not in GAMBAR_OK:      # lewati file non-gambar (misalnya Thumbs.db)
            continue
        total += 1
        if total % 500 == 0:
            print(f"  ... {total} gambar diperiksa")   # tanda skrip masih berjalan
        gambar = cv2.imread(str(file))
        if gambar is None:
            tidak_terbaca.append(file)
        elif not ai.deteksi_tangan(gambar, detektor):
            tidak_terdeteksi.append(file)

print(f"Total gambar         : {total}")
print(f"File tidak terbaca   : {len(tidak_terbaca)}")
print(f"Tangan tidak terdeteksi: {len(tidak_terdeteksi)}")

# Huruf mana yang paling sering gagal? (angka tinggi = huruf yang bentuknya sulit bagi MediaPipe)
print(pd.Series(Counter(f.parent.name for f in tidak_terdeteksi)).sort_index().to_string())

# %% 3. Lihat sendiri 8 contoh gambar yang gagal
contoh = tidak_terdeteksi[:: max(1, len(tidak_terdeteksi) // 8)][:8]
fig, sumbu = plt.subplots(2, 4, figsize=(14, 7))
for ax, file in zip(sumbu.flatten(), contoh):
    ax.imshow(cv2.cvtColor(cv2.imread(str(file)), cv2.COLOR_BGR2RGB))
    ax.set_title(file.parent.name)
    ax.axis("off")
plt.tight_layout()
plt.show()

# %% 4. Strategi cadangan: kalau gagal, coba lagi dengan cara lain
detektor_longgar = ai.buat_detektor(0.1)      # lebih mudah menerima tangan kecil/buram


def potong_tengah(gambar, bagian=0.7):
    """Potong bagian tengah (rasio sisi tetap) lalu perbesar 2x, supaya tangan kecil jadi lebih besar."""
    tinggi, lebar = gambar.shape[:2]
    t, l = int(tinggi * bagian), int(lebar * bagian)
    y, x = (tinggi - t) // 2, (lebar - l) // 2
    return cv2.resize(gambar[y:y + t, x:x + l], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)


def deteksi_dengan_cadangan(gambar):
    """Coba beberapa cara berurutan; berhenti di cara pertama yang berhasil."""
    cara = [
        lambda g: ai.deteksi_tangan(g, detektor),                    # 1. cara biasa
        lambda g: ai.deteksi_tangan(g, detektor_longgar),            # 2. ambang lebih longgar
        lambda g: ai.deteksi_tangan(potong_tengah(g), detektor),     # 3. perbesar bagian tengah
        lambda g: ai.deteksi_tangan(potong_tengah(g), detektor_longgar),
    ]
    for coba in cara:
        tangan = coba(gambar)
        if tangan:
            return tangan
    return None


selamat = []
for nomor, file in enumerate(tidak_terdeteksi, start=1):
    if deteksi_dengan_cadangan(cv2.imread(str(file))):
        selamat.append(file)
    if nomor % 200 == 0:
        print(f"  ... {nomor} dari {len(tidak_terdeteksi)} dicoba ulang")
print(f"Berhasil diselamatkan: {len(selamat)} dari {len(tidak_terdeteksi)}")

# %% 5. Buat ulang landmarks.csv dengan strategi cadangan (lalu latih ulang dengan latih_model.py)
def kode_kelompok(file):
    """Kode orang/sesi dari nama file, supaya data uji berisi orang yang belum dilihat model.
    Contoh: 'R_0001_AR.jpg' -> 'AR'. Kalau pola nama file-mu berbeda, ubah fungsi ini."""
    return file.stem.split("_")[-1]


data, label, nama_file, kelompok = [], [], [], []
for folder in sorted(DATA_DIR.iterdir()):
    if not folder.is_dir():
        continue
    for file in sorted(folder.iterdir()):
        if file.suffix.lower() not in GAMBAR_OK:
            continue
        gambar = cv2.imread(str(file))
        tangan = deteksi_dengan_cadangan(gambar) if gambar is not None else None
        if tangan:
            data.append(ai.hitung_fitur(tangan))
            label.append(folder.name)
            nama_file.append(file.name)
            kelompok.append(kode_kelompok(file))
    print("selesai huruf", folder.name)

CSV_BARU.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(data).assign(label=label, file=nama_file, kelompok=kelompok).to_csv(CSV_BARU, index=False)
print(f"landmarks.csv baru: {len(data)} dari {total} gambar")
print(pd.Series(label).value_counts().sort_index().to_string())     # cek: jumlah per huruf masih seimbang?
print("Jumlah kelompok (orang/sesi):", len(set(kelompok)), "->", sorted(set(kelompok))[:15])
# %%

"""Modul inti AI: baca gambar, deteksi tangan, hitung fitur, prediksi huruf BISINDO.

Alur pemakaian (dipanggil dari app.py):
  baca_gambar -> deteksi_tangan -> hitung_fitur -> prediksi_top3 -> gambar_kerangka
"""
import os
from pathlib import Path

# Sembunyikan pesan INFO/WARNING internal MediaPipe (tidak mengubah hasil). Harus sebelum import mediapipe.
os.environ.setdefault("GLOG_minloglevel", "2")

import cv2
import joblib
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).parent
HAND_MODEL = ROOT / "models" / "hand_landmarker.task"
MODEL_PATH = ROOT / "models" / "bisindo_svm.joblib"

FORMAT_BOLEH = {".jpg", ".jpeg", ".png"}
UKURAN_MAKS_MB = 5

# Pasangan titik yang dihubungkan untuk menggambar kerangka tangan (21 titik)
SAMBUNGAN = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # ibu jari
    (0, 5), (5, 6), (6, 7), (7, 8),            # telunjuk
    (5, 9), (9, 10), (10, 11), (11, 12),       # jari tengah
    (9, 13), (13, 14), (14, 15), (15, 16),     # jari manis
    (13, 17), (17, 18), (18, 19), (19, 20),    # kelingking
    (0, 17),                                   # telapak
]


# ---------------------------------------------------------------- 1. Validasi
def baca_gambar(data_bytes, nama_file):
    """Validasi file lalu ubah jadi gambar OpenCV. Error input dikirim sebagai ValueError."""
    ekstensi = Path(nama_file).suffix.lower()
    if ekstensi not in FORMAT_BOLEH:
        raise ValueError(f"Format '{ekstensi}' tidak didukung. Gunakan file JPG atau PNG.")

    if len(data_bytes) > UKURAN_MAKS_MB * 1024 * 1024:
        raise ValueError(f"Ukuran file lebih dari {UKURAN_MAKS_MB} MB. Gunakan foto yang lebih kecil.")

    gambar = cv2.imdecode(np.frombuffer(data_bytes, np.uint8), cv2.IMREAD_COLOR)
    if gambar is None:
        raise ValueError("File gambar rusak atau tidak bisa dibaca.")

    tinggi, lebar = gambar.shape[:2]
    if min(tinggi, lebar) < 100:
        raise ValueError("Gambar terlalu kecil (minimal 100 piksel).")

    # Perkecil foto yang sangat besar supaya proses cepat
    if max(tinggi, lebar) > 1280:
        skala = 1280 / max(tinggi, lebar)
        gambar = cv2.resize(gambar, None, fx=skala, fy=skala)
    return gambar


# ---------------------------------------------------------------- 2. Deteksi
def buat_detektor(sensitivitas=0.3):
    """Detektor tangan MediaPipe. Makin kecil sensitivitas, makin mudah tangan terdeteksi."""
    return vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(HAND_MODEL)),
            num_hands=2,
            min_hand_detection_confidence=sensitivitas,
            min_hand_presence_confidence=sensitivitas,   # default 0.5; sering menolak tangan kecil
        )
    )


def deteksi_tangan(gambar_bgr, detektor):
    """Return daftar tangan; tiap tangan = array (21, 2) berisi titik x,y. Urut kiri ke kanan."""
    rgb = cv2.cvtColor(gambar_bgr, cv2.COLOR_BGR2RGB)
    hasil = detektor.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    tangan = [np.array([[p.x, p.y] for p in t]) for t in hasil.hand_landmarks]
    tangan.sort(key=lambda t: t[0, 0])
    return tangan


# ---------------------------------------------------------------- 3. Fitur
def hitung_fitur(tangan):
    """Ubah titik tangan jadi 84 angka. Harus sama persis dengan yang dipakai saat training."""
    semua = np.vstack(tangan)
    pusat = semua.mean(axis=0)
    skala = np.abs(semua - pusat).max() + 1e-6

    fitur = np.zeros((2, 21, 2))               # slot untuk 2 tangan, kosong = 0
    for i, t in enumerate(tangan[:2]):
        fitur[i] = (t - pusat) / skala
    return fitur.flatten()


def tambah_jarak(X):
    """Tambahkan fitur jarak antar titik penting (pergelangan, ujung jari, pangkal jari) ke 84 angka dasar.
    Jarak tidak berubah walau tangan sedikit miring atau berpindah, jadi lebih tahan terhadap beda orang/kamera.
    Dipakai di dalam model (lihat latih_model.py), sehingga aplikasi tidak perlu mengubah apa pun."""
    titik = np.asarray(X, dtype=float).reshape(len(X), 2, 21, 2)
    penting = [0, 3, 4, 5, 8, 9, 12, 13, 16, 17, 20]             # 11 titik per tangan
    dua_tangan = titik[:, :, penting, :].reshape(len(X), -1, 2)  # 22 titik per foto
    jarak = np.linalg.norm(dua_tangan[:, :, None, :] - dua_tangan[:, None, :, :], axis=-1)
    i, j = np.triu_indices(dua_tangan.shape[1], k=1)             # tiap pasangan titik sekali saja
    return np.hstack([np.asarray(X, dtype=float), jarak[:, i, j]])


# ---------------------------------------------------------------- 4. Prediksi
def muat_model():
    return joblib.load(MODEL_PATH)


def prediksi_top3(model, fitur, k=3):
    """Return k huruf dengan peluang tertinggi: [(huruf, peluang), ...]."""
    peluang = model.predict_proba([fitur])[0]
    urut = np.argsort(peluang)[::-1][:k]
    return [(str(model.classes_[i]), float(peluang[i])) for i in urut]


# ---------------------------------------------------------------- 5. Tampilan
def gambar_kerangka(gambar_bgr, tangan):
    """Gambar kerangka tangan di atas foto. Return gambar RGB siap tampil."""
    kanvas = gambar_bgr.copy()
    tinggi, lebar = kanvas.shape[:2]
    tebal = max(2, lebar // 300)

    for t in tangan:
        titik = [(int(x * lebar), int(y * tinggi)) for x, y in t]
        for a, b in SAMBUNGAN:
            cv2.line(kanvas, titik[a], titik[b], (0, 255, 0), tebal)
        for p in titik:
            cv2.circle(kanvas, p, tebal + 1, (0, 0, 255), -1)
    return cv2.cvtColor(kanvas, cv2.COLOR_BGR2RGB)
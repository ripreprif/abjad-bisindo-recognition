# %% [markdown]
# # Latih model BISINDO (versi lebih jujur dan lebih tahan banting)
# Pengganti cell 4-5 di notebook lama. Letakkan di folder utama proyek, jalankan cell satu per satu.
# Prasyarat: data/processed/landmarks.csv dari diagnosa_deteksi.py (cell 5).
#
# Perbedaan dengan pelatihan lama:
#   1. Data uji berisi ORANG/SESI yang belum dilihat model (bukan foto kembar), jadi akurasinya jujur.
#   2. Data latih diperbanyak (augmentasi) agar model tidak kaget dengan variasi kecil.
#   3. Parameter SVM dicari otomatis, bukan ditebak.
#   4. Huruf yang sering tertukar ditampilkan, supaya tahu apa yang perlu diperbaiki.
#   5. Model akhir punya skor keyakinan (dibutuhkan aplikasi).

# %% 1. Muat data
from collections import Counter
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

CSV = Path("data/processed/landmarks.csv")
MODEL_PATH = Path("models/bisindo_svm.joblib")
FOLDER_HASIL = Path("hasil")
FOLDER_HASIL.mkdir(exist_ok=True)
PAKAI_AUGMENTASI = True          # False = latih tanpa data tambahan (lebih cepat)

df = pd.read_csv(CSV)
kolom_fitur = [k for k in df.columns if k not in ("label", "file", "kelompok")]
# to_numpy(...) memastikan array NumPy biasa (pandas 3 memakai tipe Arrow yang tidak cocok dengan scikit-learn)
X = df[kolom_fitur].to_numpy(dtype=float)
y = df["label"].to_numpy(dtype=str)
kelompok = df["kelompok"].to_numpy(dtype=str)

# Kalau kode orang/sesi tidak terbaca (kurang dari 3 kelompok), pakai blok 30 baris berurutan.
# Foto kembar biasanya bersebelahan, jadi satu blok tidak akan terbagi ke data latih dan uji sekaligus.
if len(set(kelompok)) < 3:
    print("PERINGATAN: kelompok orang/sesi tidak terbaca. Memakai blok 30 baris berurutan.")
    kelompok = (np.arange(len(df)) // 30).astype(str)

print(f"Data: {len(df)} baris, {len(set(y))} huruf, {len(set(kelompok))} kelompok")
print(pd.Series(y).value_counts().sort_index().to_string())

# %% 2. Bagi data: kelompok yang masuk data uji TIDAK ikut dilatih
pembagi = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
idx_latih, idx_uji = next(pembagi.split(X, y, groups=kelompok))
X_latih, y_latih, kelompok_latih = X[idx_latih], y[idx_latih], kelompok[idx_latih]
X_uji, y_uji = X[idx_uji], y[idx_uji]

print("Data latih:", len(X_latih), "| data uji:", len(X_uji))
print("Kelompok uji:", sorted(set(kelompok[idx_uji]))[:10])
tidak_terlatih = set(y_uji) - set(y_latih)
if tidak_terlatih:
    print("PERINGATAN: huruf ini ada di data uji tapi tidak di data latih:", sorted(tidak_terlatih))


# %% 3. Augmentasi: perbanyak data latih dengan variasi kecil
def augmentasi(X, label, kali=3, seed=0):
    """Tiap baris diputar sedikit (maks 12 derajat), diubah ukurannya (±10%), dan diberi noise kecil."""
    acak = np.random.default_rng(seed)
    titik = X.reshape(len(X), 2, 21, 2)                         # (baris, tangan, titik, x/y)
    ada_tangan = (np.abs(titik).sum(axis=(2, 3)) > 0)[:, :, None, None]   # slot tangan kosong tetap kosong

    hasil_X, hasil_label = [X], [label]
    for _ in range(kali):
        sudut = np.radians(acak.uniform(-12, 12, size=(len(X), 1, 1)))
        skala = acak.uniform(0.9, 1.1, size=(len(X), 1, 1, 1))
        x, y_ = titik[..., 0], titik[..., 1]
        baru = np.stack([x * np.cos(sudut) - y_ * np.sin(sudut),
                         x * np.sin(sudut) + y_ * np.cos(sudut)], axis=-1)
        baru = (baru * skala + acak.normal(0, 0.01, baru.shape)) * ada_tangan
        hasil_X.append(baru.reshape(len(X), -1))
        hasil_label.append(label)
    return np.vstack(hasil_X), np.concatenate(hasil_label)


X_fit, y_fit = augmentasi(X_latih, y_latih) if PAKAI_AUGMENTASI else (X_latih, y_latih)
print("Data latih setelah augmentasi:", len(X_fit))

# %% 4. Cari parameter SVM terbaik (validasi silang per kelompok, tanpa augmentasi agar cepat)
cari = GridSearchCV(
    make_pipeline(StandardScaler(), SVC(class_weight="balanced")),
    param_grid={"svc__C": [3, 10, 30, 100], "svc__gamma": ["scale", 0.02]},
    cv=GroupKFold(n_splits=3),
    n_jobs=-1,
)
cari.fit(X_latih, y_latih, groups=kelompok_latih)
print("Parameter terbaik:", cari.best_params_)
print("Akurasi validasi silang:", round(cari.best_score_, 4))

# %% 5. Bandingkan model pada data uji (orang/sesi yang belum pernah dilihat)
calon = {
    "SVM (hasil tuning)": clone(cari.best_estimator_),
    "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=42),
}
for nama, model in calon.items():
    model.fit(X_fit, y_fit)
    print(f"{nama:20s} akurasi uji: {model.score(X_uji, y_uji):.4f}")

# %% 6. Baca kesalahan: huruf mana yang tertukar?
model_terbaik = calon["SVM (hasil tuning)"]
prediksi = model_terbaik.predict(X_uji)

print(classification_report(y_uji, prediksi, zero_division=0))
print("Pasangan paling sering tertukar (asli -> tebakan):")
for (asli, tebakan), jumlah in Counter((a, b) for a, b in zip(y_uji, prediksi) if a != b).most_common(8):
    print(f"  {asli} -> {tebakan}: {jumlah}x")

fig, ax = plt.subplots(figsize=(11, 11))
ConfusionMatrixDisplay.from_predictions(y_uji, prediksi, ax=ax, xticks_rotation=90, colorbar=False)
fig.savefig(FOLDER_HASIL / "confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()

# %% 7. Latih model akhir dengan SEMUA data, beri skor keyakinan, lalu simpan
# Akurasi untuk laporan: pakai angka dari cell 5 (data uji sekarang ikut dilatih, jadi tidak bisa dinilai lagi).
terbaik = cari.best_params_
X_semua, y_semua = augmentasi(X, y) if PAKAI_AUGMENTASI else (X, y)

model_akhir = make_pipeline(
    StandardScaler(),
    CalibratedClassifierCV(
        SVC(C=terbaik["svc__C"], gamma=terbaik["svc__gamma"], class_weight="balanced"),
        cv=3,
    ),
)
model_akhir.fit(X_semua, y_semua)

MODEL_PATH.parent.mkdir(exist_ok=True)
joblib.dump(model_akhir, MODEL_PATH)
print("Model disimpan di", MODEL_PATH, "| punya skor keyakinan:", hasattr(model_akhir, "predict_proba"))
# %%
print(df["file"].sample(10, random_state=1).to_list())
print(df["kelompok"].value_counts().head(10))
print(df.groupby("label")["kelompok"].nunique().describe())
# %%

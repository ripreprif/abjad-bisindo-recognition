# %% [markdown]
# # Latih & Bandingkan Model BISINDO (SVM vs Random Forest)
# Letakkan di folder utama proyek, jalankan cell satu per satu (Run Cell).
# Prasyarat: data/processed/landmarks.csv dari diagnosa_deteksi.py (cell 5).
#
# Alur: muat data -> bagi per blok foto -> tuning SVM & RF -> bandingkan -> latih model terbaik & simpan

# %% 1. Muat data dan pengaturan
import importlib
from collections import Counter
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

import ai_core as ai

importlib.reload(ai)                  # selalu pakai ai_core.py terbaru, walau kernel sudah lama menyala

CSV = Path("data/processed/landmarks.csv")
MODEL_PATH = Path("models/bisindo_svm.joblib")
PAKAI_FITUR_JARAK = True              # coba True dan False, bandingkan akurasinya untuk laporan

df = pd.read_csv(CSV)
X = df[[k for k in df.columns if k not in ("label", "file", "kelompok")]].to_numpy(dtype=float)
y = df["label"].to_numpy(dtype=str)

# Kelompok = blok 20 nomor foto berurutan (mis. 'K_0091_AR.jpg' -> nomor 91 -> blok 4).
# Foto bernomor dekat hampir kembar; satu blok tidak akan terbagi ke data latih dan uji sekaligus.
nomor = df["file"].str.extract(r"^[A-Za-z]+_(\d+)")[0].fillna("0").astype(int)
kelompok = (nomor // 20).astype(str).to_numpy(dtype=str)
assert len(set(kelompok)) >= 3, "Nomor foto tidak terbaca dari nama file. Cek kolom 'file' di CSV."

print(f"{len(df)} baris | {len(set(y))} huruf | {len(set(kelompok))} blok foto")


def buat_model(pengklasifikasi, pakai_scaler=True):
    """Rangkaian model: (fitur jarak) -> (standarisasi) -> pengklasifikasi. Semuanya ikut tersimpan."""
    langkah = [FunctionTransformer(ai.tambah_jarak)] if PAKAI_FITUR_JARAK else []
    if pakai_scaler:
        langkah.append(StandardScaler())
    langkah.append(pengklasifikasi)
    return make_pipeline(*langkah)


# %% 2. Bagi data: blok foto yang masuk data uji TIDAK ikut dilatih
for seed in range(100):               # cari pembagian: data uji 15-30% dan semua huruf ikut dilatih
    pembagi = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    idx_latih, idx_uji = next(pembagi.split(X, y, groups=kelompok))
    if 0.15 <= len(idx_uji) / len(X) <= 0.30 and set(y[idx_uji]) <= set(y[idx_latih]):
        break

print(f"Data latih: {len(idx_latih)} | data uji: {len(idx_uji)} ({len(idx_uji) / len(X):.0%})")

# %% 3. Cari parameter terbaik untuk SVM dan Random Forest (validasi silang per blok foto)
cv_grup = GroupKFold(n_splits=3)

cari_svm = GridSearchCV(
    buat_model(SVC(class_weight="balanced"), pakai_scaler=True),
    param_grid={"svc__C": [10, 30, 100, 300], "svc__gamma": ["scale", 0.02, 0.005, 0.002]},
    cv=cv_grup,
    n_jobs=-1,
)
cari_svm.fit(X[idx_latih], y[idx_latih], groups=kelompok[idx_latih])

cari_rf = GridSearchCV(
    buat_model(RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1), pakai_scaler=False),
    param_grid={"randomforestclassifier__n_estimators": [200, 400], "randomforestclassifier__max_depth": [None, 20, 30]},
    cv=cv_grup,
    n_jobs=-1,
)
cari_rf.fit(X[idx_latih], y[idx_latih], groups=kelompok[idx_latih])

# %% 4. Bandingkan SVM vs Random Forest pada data uji (blok foto yang belum pernah dilihat model)
pred_svm = cari_svm.best_estimator_.predict(X[idx_uji])
pred_rf = cari_rf.best_estimator_.predict(X[idx_uji])

perbandingan = pd.DataFrame([
    {
        "Model": "SVM (RBF)",
        "Akurasi CV": round(cari_svm.best_score_, 4),
        "Akurasi Uji": round(accuracy_score(y[idx_uji], pred_svm), 4),
        "F1-Macro": round(f1_score(y[idx_uji], pred_svm, average="macro"), 4),
        "F1-Weighted": round(f1_score(y[idx_uji], pred_svm, average="weighted"), 4),
        "Parameter Terbaik": str(cari_svm.best_params_),
    },
    {
        "Model": "Random Forest",
        "Akurasi CV": round(cari_rf.best_score_, 4),
        "Akurasi Uji": round(accuracy_score(y[idx_uji], pred_rf), 4),
        "F1-Macro": round(f1_score(y[idx_uji], pred_rf, average="macro"), 4),
        "F1-Weighted": round(f1_score(y[idx_uji], pred_rf, average="weighted"), 4),
        "Parameter Terbaik": str(cari_rf.best_params_),
    },
])
print("\n=== PERBANDINGAN SVM vs RANDOM FOREST ===")
print(perbandingan.to_string(index=False))

# Pilih model terbaik berdasarkan Akurasi Uji
pakai_svm = accuracy_score(y[idx_uji], pred_svm) >= accuracy_score(y[idx_uji], pred_rf)
nama_terbaik = "SVM (RBF)" if pakai_svm else "Random Forest"
prediksi = pred_svm if pakai_svm else pred_rf
estimator_terbaik = cari_svm.best_estimator_ if pakai_svm else cari_rf.best_estimator_

print(f"\nModel terbaik: {nama_terbaik}")
print(classification_report(y[idx_uji], prediksi, zero_division=0))

print("Pasangan huruf yang paling sering tertukar (asli -> tebakan):")
for (asli, tebakan), jumlah in Counter((a, b) for a, b in zip(y[idx_uji], prediksi) if a != b).most_common(8):
    print(f"  {asli} -> {tebakan}: {jumlah}x")

Path("hasil").mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(11, 11))
ConfusionMatrixDisplay.from_predictions(y[idx_uji], prediksi, ax=ax, xticks_rotation=90, colorbar=False)
ax.set_title(f"Confusion Matrix - {nama_terbaik}")
fig.savefig("hasil/confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# Pembanding untuk laporan: pembagian acak (cara lama) terlihat lebih tinggi karena foto kembar ikut terbagi
X_a, X_b, y_a, y_b = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
model_acak = clone(estimator_terbaik).fit(X_a, y_a)
print("Akurasi pembagian ACAK (cara lama, bocor):", round(model_acak.score(X_b, y_b), 4))

# %% 5. Latih model akhir dengan SEMUA data, beri skor keyakinan, lalu simpan
# Untuk laporan pakai akurasi dari cell 4 (data uji sekarang ikut dilatih, jadi tidak bisa dinilai lagi).
if pakai_svm:
    p = cari_svm.best_params_
    model_akhir = buat_model(
        CalibratedClassifierCV(
            SVC(C=p["svc__C"], gamma=p["svc__gamma"], class_weight="balanced"),
            cv=3,
        ),
        pakai_scaler=True,
    )
else:
    p = cari_rf.best_params_
    model_akhir = buat_model(
        CalibratedClassifierCV(
            RandomForestClassifier(
                n_estimators=p["randomforestclassifier__n_estimators"],
                max_depth=p["randomforestclassifier__max_depth"],
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
            cv=3,
        ),
        pakai_scaler=False,
    )

model_akhir.fit(X, y)

MODEL_PATH.parent.mkdir(exist_ok=True)
joblib.dump(model_akhir, MODEL_PATH)
print("Model disimpan di", MODEL_PATH, "| punya skor keyakinan:", hasattr(model_akhir, "predict_proba"))
# %%

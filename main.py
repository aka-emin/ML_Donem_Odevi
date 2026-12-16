"""
BMM4111 Makine Ogrenmesi Donem Odevi
Bir veri kumesi, uc problem: siniflandirma, regresyon ve kumeleme.

Calistirma:
    python main.py

Veri:
    UCI Adult / Census Income (OpenML data_id=1590)
    https://archive.ics.uci.edu/dataset/2/adult

Gorevler ve hedefler:
    1) Siniflandirma : hedef = gelir sinifi (class: <=50K / >50K)
    2) Regresyon     : hedef = age (yas)
    3) Kumeleme      : hedef kullanilmaz (ne gelir sinifi ne de yas girdidir)
"""

import os
import re
import sys
import platform
import warnings

# Yalnızca gürültü yapan FutureWarning uyarıları gizlenir.
# ConvergenceWarning (MLP yakınsama uyarısı) bilerek GİZLENMEZ; uyarı çıkarsa
# modelin yeterince eğitilmediğini görebilmemiz ve max_iter'i artırabilmemiz gerekir.
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Ekran olmayan ortamlarda da grafiklerin dosyaya kaydedilmesini sağlar.
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, KFold, cross_val_score, GridSearchCV
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, ConfusionMatrixDisplay,
    mean_absolute_error, mean_squared_error, r2_score, silhouette_score
)
from sklearn.cluster import KMeans

# ----------------------------------------------------------------------------
# GENEL AYARLAR
# ----------------------------------------------------------------------------
RANDOM_STATE = 42          # Tüm rastgele işlemlerde aynı sonuçlar için sabit tohum.
OUTPUT_DIR = "sonuclar"    # Tüm tablo ve grafikler bu klasöre yazılır.
POS_LABEL = ">50K"         # Sınıflandırmadaki pozitif (ilgilendiğimiz, az görülen) sınıf.
MLP_MAX_ITER = 300         # MLP için en fazla iterasyon (yakınsama uyarısı çıkarsa artırın).

# ----------------------------------------------------------------------------
# KÜMELEME AYARLARI
# ----------------------------------------------------------------------------
# Denenecek küme sayıları (2, 3, ..., 10).
K_ARALIGI = range(2, 11)

# Final modelde kullanılacak küme sayısı.
#   * None bırakırsan: silhouette skorunun en yüksek olduğu k otomatik kullanılır (varsayılan).
#   * Bir sayı yazarsan (ör. K_KUME = 4): o sayı kullanılır.
# NOT: Programı bir kez çalıştırıp "kumeleme_k_secimi.png" grafiğine (dirsek + silhouette)
# bakarak KENDİN KARAR VER; gerekirse buraya sabit bir sayı yaz ve tekrar çalıştır.
K_KUME = None

# Silhouette hesabı O(n^2) olduğu için Inertia ve Silhouette aynı sabit örneklemde hesaplanır.
KUME_ORNEKLEM = 5000

# Kümelemede log1p uygulanacak çarpık dağılımlı sütunlar (değerlerin çoğu 0, birkaçı çok büyük).
LOG_SUTUNLAR = ["capital-gain", "capital-loss"]

# Küme yorumunda (kümelemeye girmeden) incelenecek kategorik sütunlar.
YORUM_KATEGORIK = ["sex", "marital-status", "occupation", "relationship", "workclass"]


# ----------------------------------------------------------------------------
# YARDIMCI FONKSİYONLAR
# ----------------------------------------------------------------------------
def dosya_adi(metin):
    """Model/sütun adını Türkçe karakter ve boşluk içermeyen dosya adına çevirir."""
    return re.sub(r"[^a-z0-9]+", "_", str(metin).lower()).strip("_")


def yol(ad):
    """Çıktı klasörü içindeki dosya yolunu üretir."""
    return os.path.join(OUTPUT_DIR, ad)


def surumleri_yaz():
    """Kullanılan kütüphane sürümlerini ekrana yazar ve dosyaya kaydeder (yeniden üretilebilirlik)."""
    import sklearn
    satirlar = [
        f"python: {platform.python_version()}",
        f"numpy: {np.__version__}",
        f"pandas: {pd.__version__}",
        f"scikit-learn: {sklearn.__version__}",
        f"matplotlib: {matplotlib.__version__}",
        f"RANDOM_STATE: {RANDOM_STATE}",
    ]
    print("Ortam surumleri:")
    for satir in satirlar:
        print("  " + satir)
    with open(yol("ortam_surumleri.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(satirlar) + "\n")


def make_preprocessor(X):
    """Sayisal/kategorik sutunlari ayirir ve uygun on isleme adimlarini kurar.

    Bu nesne her zaman bir Pipeline'in ilk adimi olarak kullanilir; boylece
    medyan, ortalama, standart sapma ve kategori listeleri YALNIZ egitim
    (veya capraz dogrulamadaki egitim kati) verisinden ogrenilir.
    """
    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_cols),
        ("categorical", categorical_pipeline, categorical_cols)
    ])
    return preprocessor


def make_cluster_preprocessor(X):
    """Yalnızca KÜMELEME için ön işleme: capital-gain/loss'a log1p + ölçekleme.

    Siniflandirma/regresyondaki make_preprocessor() degistirilmez. Kumeleme
    kendine ozel bu ColumnTransformer'i kullanir; log1p yalnizca burada uygulanir.
    Kumeleme gozetimsiz oldugu ve train/test ayrimi olmadigi icin tum veriye fit edilir.
    """
    log_cols = [c for c in LOG_SUTUNLAR if c in X.columns]
    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    other_numeric = [c for c in numeric_cols if c not in log_cols]
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    # Çarpık sütunlar: eksik doldur -> log(1+x) -> ölçekle.
    # log1p, 0 değerini 0 bırakır (log(0) hatası olmaz) ve uç değerlerin etkisini azaltır.
    log_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler())
    ])
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        # PCA yoğun (dense) matris istediği için sparse_output=False.
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return ColumnTransformer([
        ("log_numeric", log_pipeline, log_cols),
        ("numeric", numeric_pipeline, other_numeric),
        ("categorical", categorical_pipeline, categorical_cols)
    ])


def mape(y_true, y_pred):
    """Ortalama mutlak yüzde hata (%). Yaş >= 17 olduğu için sıfıra bölme sorunu yoktur."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-8))) * 100


def load_data():
    """Adult veri kumesini OpenML uzerinden indirir."""
    print("Veri kumesi OpenML'den indiriliyor...")
    dataset = fetch_openml(data_id=1590, as_frame=True)
    data = dataset.frame.copy()

    # "fnlwgt" sütunu çıkarılır: Bu sütun bir kişinin özelliği değil, nüfus sayımında o satırın
    # temsil ettiği kişi sayısını gösteren ÖRNEKLEME AĞIRLIĞIDIR. Bireyin gelirini/yaşını
    # açıklayan gerçek bir özellik olmadığı için modellere girmesi anlamsızdır.
    # "education" sütunu çıkarılır: "education-num" ile birebir aynı bilgiyi (eğitim düzeyi)
    # metin olarak taşıyan KOPYA sütundur. Kalırsa aynı bilgi iki kez girer (gereksiz
    # boyut artışı + gereksiz One-Hot sütunları). Sıralı sayısal olan "education-num" tutulur.
    data = data.drop(columns=["fnlwgt", "education"], errors="ignore")

    target_candidates = [
        col for col in data.columns
        if str(col).lower() in ("class", "income")
    ]
    if not target_candidates:
        raise ValueError("Gelir hedef sutunu bulunamadi: " + str(list(data.columns)))

    income_col = target_candidates[0]
    data[income_col] = data[income_col].astype("string").str.strip().str.rstrip(".")
    data = data.replace("?", np.nan)

    # Yas sutununun sayisal oldugundan emin ol.
    data["age"] = pd.to_numeric(data["age"], errors="coerce")

    print(f"Veri boyutu: {data.shape[0]} satir, {data.shape[1]} sutun")
    print("(fnlwgt ve education sutunlari veriden cikarildi)")
    return data, income_col


# ----------------------------------------------------------------------------
# VERİ TANIMA
# ----------------------------------------------------------------------------
def veri_tanima(data, income_col):
    """Veriyi tanımak için betimsel istatistik, eksik değer, hedef dağılımı ve grafikler üretir.

    Bu adım yalnızca GÖZLEM içindir; hiçbir parametre öğrenilmez, model eğitilmez.
    """
    print("\n" + "=" * 65)
    print("0) VERI TANIMA")
    print("=" * 65)

    numeric_cols = data.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [c for c in data.columns if c not in numeric_cols]

    data.head(10).to_csv(yol("veri_ornekleri.csv"), index=False)

    # Sayısal ve kategorik betimsel özet.
    data[numeric_cols].describe().T.to_csv(yol("veri_tanima_sayisal_ozet.csv"))
    data[categorical_cols].astype(object).describe().T.to_csv(
        yol("veri_tanima_kategorik_ozet.csv")
    )
    print("\nSayisal ozet (describe):")
    print(data[numeric_cols].describe().T.round(2).to_string())

    # Yinelenen satırlar.
    yinelenen = int(data.duplicated().sum())
    print(f"\nYinelenen satir sayisi: {yinelenen} ({yinelenen / len(data) * 100:.2f}%)")

    # Eksik değer sayısı ve oranı.
    eksik = pd.DataFrame({
        "Eksik deger sayisi": data.isna().sum(),
        "Eksik oran (%)": (data.isna().mean() * 100).round(2)
    })
    eksik.index.name = "Sutun"
    eksik.to_csv(yol("eksik_deger_raporu.csv"))
    print("\nEksik degerler (yalnizca eksigi olan sutunlar):")
    print(eksik[eksik["Eksik deger sayisi"] > 0].to_string())

    # Hedef sınıf dağılımı (sayı ve oran) + bar grafiği.
    sayim = data[income_col].astype(str).value_counts()
    dagilim = pd.DataFrame({
        "Gozlem sayisi": sayim,
        "Oran (%)": (sayim / sayim.sum() * 100).round(2)
    })
    dagilim.index.name = "Sinif"
    dagilim.to_csv(yol("hedef_sinif_dagilimi.csv"))
    print("\nHedef sinif dagilimi:")
    print(dagilim.to_string())

    plt.figure(figsize=(5, 4))
    cubuklar = plt.bar(dagilim.index, dagilim["Gozlem sayisi"], color=["#4C72B0", "#DD8452"])
    for cubuk, oran in zip(cubuklar, dagilim["Oran (%)"]):
        plt.text(cubuk.get_x() + cubuk.get_width() / 2, cubuk.get_height(),
                 f"%{oran}", ha="center", va="bottom")
    plt.xlabel("Gelir sınıfı")
    plt.ylabel("Gözlem sayısı")
    plt.title("Hedef sınıf dağılımı (dengesiz)")
    plt.tight_layout()
    plt.savefig(yol("hedef_sinif_dagilimi.png"), dpi=150)
    plt.close()

    # Sayısal sütunlar için boxplot ve histogram (her sütunun ölçeği farklı olduğu için ayrı eksen).
    n = len(numeric_cols)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 4))
    for ax, col in zip(np.atleast_1d(axes), numeric_cols):
        ax.boxplot(data[col].dropna())
        ax.set_title(col)
    plt.suptitle("Sayısal sütunlar - boxplot (aykırı değer incelemesi)")
    plt.tight_layout()
    plt.savefig(yol("sayisal_boxplot.png"), dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 4))
    for ax, col in zip(np.atleast_1d(axes), numeric_cols):
        ax.hist(data[col].dropna(), bins=30, color="#4C72B0")
        ax.set_title(col)
    plt.suptitle("Sayısal sütunlar - histogram")
    plt.tight_layout()
    plt.savefig(yol("sayisal_histogram.png"), dpi=150)
    plt.close()

    # capital-gain için özel/aykırı değer gözlemi.
    if "capital-gain" in data.columns:
        gain = data["capital-gain"]
        print(f"\ncapital-gain == 99999 olan satir sayisi: {int((gain == 99999).sum())}")
        print(f"capital-gain == 0 orani: %{(gain == 0).mean() * 100:.2f}")
        print("(99999 gercek bir tutar degil, ust sinir/ozel kodlanmis deger gibi gorunur.)")
    if "capital-loss" in data.columns:
        print(f"capital-loss == 0 orani: %{(data['capital-loss'] == 0).mean() * 100:.2f}")


# ----------------------------------------------------------------------------
# 1) SINIFLANDIRMA
# ----------------------------------------------------------------------------
def siniflandirma_satiri(ad, cv_f1, pipeline, X_train, y_train, X_test, y_test):
    """Eğitilmiş pipeline için tablo satırını ve test tahminlerini üretir.

    Test kümesi burada YALNIZ raporlama için kullanılır; model seçimi CV skoruna göre yapılır.
    """
    train_pred = pipeline.predict(X_train)
    test_pred = pipeline.predict(X_test)
    satir = {
        "Model": ad,
        "CV F1 macro": cv_f1,
        "Egitim F1 macro": f1_score(y_train, train_pred, average="macro"),
        "Test F1 macro": f1_score(y_test, test_pred, average="macro"),
        "Test Accuracy": accuracy_score(y_test, test_pred),
        "Test Precision macro": precision_score(
            y_test, test_pred, average="macro", zero_division=0
        ),
        "Test Recall macro": recall_score(
            y_test, test_pred, average="macro", zero_division=0
        ),
        # Pozitif sınıf (>50K) için ayrı metrikler: sınıf dengesiz olduğu için
        # azınlık sınıfın başarısı accuracy içinde "kaybolur", bu yüzden ayrıca bakıyoruz.
        "Test Precision >50K": precision_score(
            y_test, test_pred, pos_label=POS_LABEL, zero_division=0
        ),
        "Test Recall >50K": recall_score(
            y_test, test_pred, pos_label=POS_LABEL, zero_division=0
        ),
        "Test F1 >50K": f1_score(
            y_test, test_pred, pos_label=POS_LABEL, zero_division=0
        ),
    }
    return satir, test_pred


def run_classification(data, income_col):
    """Gelir sinifini tahmin eder; age hedef sizintisini engellemek icin X'ten cikarir."""
    print("\n" + "=" * 65)
    print("1) SINIFLANDIRMA")
    print("=" * 65)

    work = data.dropna(subset=[income_col]).copy()
    y = work[income_col].astype(str)
    # age regresyonun hedefi olduğu için sınıflandırmada özellik olarak kullanılmaz.
    X = work.drop(columns=[income_col, "age"], errors="ignore")

    # ÖNCE eğitim/test bölünür (sınıflar dengesiz olduğu için stratify=y).
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    siniflar = sorted(y.unique())
    if POS_LABEL not in siniflar:
        raise ValueError(f"Pozitif sinif '{POS_LABEL}' hedefte yok: {siniflar}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    baseline_adi = "Baseline (en sik sinif)"
    models = {
        baseline_adi: DummyClassifier(strategy="most_frequent"),
        "Lojistik Regresyon": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }

    rows = []
    test_tahminleri = {}
    fitted_models = {}

    for name, estimator in models.items():
        pipeline = Pipeline([
            ("preprocessing", make_preprocessor(X_train)),
            ("model", estimator)
        ])
        # CV yalnız X_train üzerinde; ön işleme her katın eğitim kısmından öğrenilir.
        cv_f1 = cross_val_score(
            pipeline, X_train, y_train, cv=cv,
            scoring="f1_macro", n_jobs=-1
        ).mean()
        pipeline.fit(X_train, y_train)
        satir, test_pred = siniflandirma_satiri(
            name, cv_f1, pipeline, X_train, y_train, X_test, y_test
        )
        rows.append(satir)
        test_tahminleri[name] = test_pred
        fitted_models[name] = pipeline

    # --- ANN hiperparametre/mimari denemesi (yalnız X_train üzerinde, 5 katlı CV) ---
    # Izgara: 4 mimari x 2 alpha (L2 düzenlileştirme) = 8 kombinasyon.
    # return_train_score=True: her kombinasyonun eğitim skorunu da alırız; "eğitim - CV"
    # farkı büyükse aşırı uyum (overfitting) vardır.
    ann_pipeline = Pipeline([
        ("preprocessing", make_preprocessor(X_train)),
        ("model", MLPClassifier(
            max_iter=MLP_MAX_ITER, early_stopping=True, random_state=RANDOM_STATE
        ))
    ])
    search = GridSearchCV(
        ann_pipeline,
        param_grid={
            "model__hidden_layer_sizes": [(16,), (64,), (128,), (64, 32)],
            "model__alpha": [1e-4, 1.0],
        },
        scoring="f1_macro", cv=cv, n_jobs=-1,
        return_train_score=True, refit=True
    )
    search.fit(X_train, y_train)

    res = search.cv_results_
    ann_tablo = pd.DataFrame({
        "Mimari": [str(p) for p in res["param_model__hidden_layer_sizes"]],
        "Alpha": [float(a) for a in res["param_model__alpha"]],
        "Ortalama CV F1 macro": res["mean_test_score"],
        "Ortalama Egitim F1 macro": res["mean_train_score"],
    })
    ann_tablo["Fark (Egitim - CV)"] = (
        ann_tablo["Ortalama Egitim F1 macro"] - ann_tablo["Ortalama CV F1 macro"]
    )
    ann_tablo.to_csv(yol("ann_hiperparametre_denemesi.csv"), index=False)
    print("\nANN hiperparametre denemesi (GridSearchCV, yalniz X_train):")
    print(ann_tablo.round(4).to_string(index=False))
    print("ANN en iyi parametreler:", search.best_params_)
    print("ANN en iyi CV F1 macro:", round(search.best_score_, 4))

    # Aramanın bulduğu en iyi ANN (X_train'in tamamında yeniden eğitilmiş) tabloya girer.
    ann_adi = "ANN (MLP)"
    best_ann = search.best_estimator_
    satir, test_pred = siniflandirma_satiri(
        ann_adi, search.best_score_, best_ann, X_train, y_train, X_test, y_test
    )
    rows.append(satir)
    test_tahminleri[ann_adi] = test_pred
    fitted_models[ann_adi] = best_ann

    # --- Sonuç tablosu (CV, eğitim, test hepsi önce tamamen hesaplanır) ---
    results = pd.DataFrame(rows)
    results.to_csv(yol("siniflandirma_sonuclari.csv"), index=False)
    print("\nSiniflandirma karsilastirmasi:")
    print(results.round(4).to_string(index=False))

    # --- Model seçimi: baseline hariç, CV F1 macro'su en yüksek model ---
    # Seçim yalnız CV skoruna göre yapılır; test skoru seçimde KULLANILMAZ.
    adaylar = results[results["Model"] != baseline_adi]
    secilen = adaylar.loc[adaylar["CV F1 macro"].idxmax(), "Model"]
    print(f"\nCV F1 macro'ya gore secilen siniflandirma modeli: {secilen}")

    # Her model için ayrı karmaşıklık matrisi (dosya adları Türkçe karaktersiz).
    for name, pred in test_tahminleri.items():
        ConfusionMatrixDisplay.from_predictions(
            y_test, pred, labels=siniflar, xticks_rotation=45
        )
        plt.title(f"{name} - Karmaşıklık Matrisi (test)")
        plt.tight_layout()
        plt.savefig(yol(f"karmasiklik_matrisi_{dosya_adi(name)}.png"), dpi=150)
        plt.close()

    # Seçilen model için ana karmaşıklık matrisi ve classification_report.
    ConfusionMatrixDisplay.from_predictions(
        y_test, test_tahminleri[secilen], labels=siniflar, xticks_rotation=45
    )
    plt.title(f"{secilen} - Karmaşıklık Matrisi (test)")
    plt.tight_layout()
    plt.savefig(yol("siniflandirma_karmasiklik_matrisi.png"), dpi=150)
    plt.close()

    rapor = classification_report(y_test, test_tahminleri[secilen], digits=4)
    print(f"\n{secilen} siniflandirma raporu (test):")
    print(rapor)
    with open(yol("siniflandirma_raporu.txt"), "w", encoding="utf-8") as f:
        f.write(f"Secilen model (CV F1 macro): {secilen}\n\n{rapor}")


# ----------------------------------------------------------------------------
# 2) REGRESYON
# ----------------------------------------------------------------------------
def run_regression(data, income_col):
    """Kisinin yasini diger ozelliklerden tahmin eder."""
    print("\n" + "=" * 65)
    print("2) REGRESYON")
    print("=" * 65)

    work = data.dropna(subset=["age"]).copy()
    y = work["age"].astype(float)
    # Gelir sınıfı sınıflandırmanın hedefi olduğu için regresyonda özellik olarak kullanılmaz.
    X = work.drop(columns=["age", income_col], errors="ignore")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    baseline_adi = "Baseline (ortalama)"
    models = {
        baseline_adi: DummyRegressor(strategy="mean"),
        # Doğrusal model: aynı ön işleme ile Ridge (L2 düzenlileştirmeli doğrusal regresyon).
        "Ridge": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "ANN (MLP)": MLPRegressor(
            hidden_layer_sizes=(64,), max_iter=MLP_MAX_ITER,
            early_stopping=True, random_state=RANDOM_STATE
        )
    }

    rows = []
    test_tahminleri = {}

    for name, estimator in models.items():
        pipeline = Pipeline([
            ("preprocessing", make_preprocessor(X_train)),
            ("model", estimator)
        ])
        # CV RMSE tüm modeller için yalnız X_train üzerinde hesaplanır.
        cv_rmse = -cross_val_score(
            pipeline, X_train, y_train, cv=cv,
            scoring="neg_root_mean_squared_error", n_jobs=-1
        ).mean()

        pipeline.fit(X_train, y_train)
        train_pred = pipeline.predict(X_train)
        test_pred = pipeline.predict(X_test)

        rows.append({
            "Model": name,
            "CV RMSE": cv_rmse,
            "MAE Egitim": mean_absolute_error(y_train, train_pred),
            "MAE Test": mean_absolute_error(y_test, test_pred),
            "MSE Egitim": mean_squared_error(y_train, train_pred),
            "MSE Test": mean_squared_error(y_test, test_pred),
            "RMSE Egitim": mean_squared_error(y_train, train_pred) ** 0.5,
            "RMSE Test": mean_squared_error(y_test, test_pred) ** 0.5,
            "R2 Egitim": r2_score(y_train, train_pred),
            "R2 Test": r2_score(y_test, test_pred),
            "MAPE Egitim (%)": mape(y_train, train_pred),
            "MAPE Test (%)": mape(y_test, test_pred),
        })
        test_tahminleri[name] = test_pred

    results = pd.DataFrame(rows)
    results.to_csv(yol("regresyon_sonuclari.csv"), index=False)
    print("\nRegresyon karsilastirmasi:")
    print(results.round(4).to_string(index=False))

    # Model seçimi: baseline hariç, CV RMSE'si EN DÜŞÜK model.
    # (Önceki hata: seçim test RMSE'ye göre yapılıyordu = test verisi sızıntısı.)
    adaylar = results[results["Model"] != baseline_adi]
    best_name = adaylar.loc[adaylar["CV RMSE"].idxmin(), "Model"]
    best_pred = test_tahminleri[best_name]

    # Grafik seçilen model için çizilir; test sonuçları yalnız raporlama içindir.
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, best_pred, alpha=0.25)
    limits = [
        min(y_test.min(), best_pred.min()),
        max(y_test.max(), best_pred.max())
    ]
    plt.plot(limits, limits, "r--")
    plt.xlabel("Gerçek yaş")
    plt.ylabel("Tahmin edilen yaş")
    plt.title(f"Gerçek - Tahmin ({best_name})")
    plt.tight_layout()
    plt.savefig(yol("regresyon_gercek_tahmin.png"), dpi=150)
    plt.close()
    print("CV RMSE'ye gore secilen regresyon modeli:", best_name)


# ----------------------------------------------------------------------------
# 3) KÜMELEME
# ----------------------------------------------------------------------------
def run_clustering(data, income_col):
    """Hedef sutunlarini kullanmadan K-Means ile gozlemleri gruplar."""
    print("\n" + "=" * 65)
    print("3) KUMELEME")
    print("=" * 65)

    # Kümelemeye ne gelir sınıfı ne de yaş girer.
    X = data.drop(columns=["age", income_col], errors="ignore").copy()
    X_transformed = make_cluster_preprocessor(X).fit_transform(X)

    # Inertia ve Silhouette AYNI sabit örneklem üzerinde hesaplanır.
    rng = np.random.RandomState(RANDOM_STATE)
    sample_size = min(KUME_ORNEKLEM, X_transformed.shape[0])
    indices = rng.choice(X_transformed.shape[0], size=sample_size, replace=False)
    sample = X_transformed[indices]

    rows = []
    for k in K_ARALIGI:
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(sample)
        rows.append({
            "k": k,
            "Silhouette": silhouette_score(sample, labels),
            "Inertia": model.inertia_
        })

    scores = pd.DataFrame(rows)
    # Dirsek yöntemini okumayı kolaylaştırmak için bir önceki k'ya göre inertia düşüş yüzdesi.
    scores["Inertia dusus (%)"] = -scores["Inertia"].pct_change() * 100
    scores.to_csv(yol("kumeleme_k_secimi.csv"), index=False)
    onerilen_k = int(scores.loc[scores["Silhouette"].idxmax(), "k"])

    print("Kume sayisi karsilastirmasi:")
    print(scores.round(4).to_string(index=False))
    print("Silhouette degerine gore onerilen k:", onerilen_k)
    print("Dirsek (inertia) icin 'Inertia dusus (%)' sutununa ve grafige bakin: "
          "dusus belirgin sekilde yavaslayan k dirsek noktasidir.")

    # Dirsek (inertia) ve silhouette yan yana tek PNG.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(scores["k"], scores["Inertia"], marker="o")
    axes[0].set_xlabel("Küme sayısı (k)")
    axes[0].set_ylabel("Inertia")
    axes[0].set_title("Dirsek yöntemi (Inertia)")
    axes[1].plot(scores["k"], scores["Silhouette"], marker="o", color="#DD8452")
    axes[1].axvline(onerilen_k, color="gray", linestyle="--",
                    label=f"En yüksek silhouette: k={onerilen_k}")
    axes[1].set_xlabel("Küme sayısı (k)")
    axes[1].set_ylabel("Silhouette")
    axes[1].set_title("Silhouette skoru")
    axes[1].legend()
    for ax in axes:
        ax.set_xticks(list(K_ARALIGI))
    plt.tight_layout()
    plt.savefig(yol("kumeleme_k_secimi.png"), dpi=150)
    plt.close()

    # Final k: K_KUME None ise silhouette önerisi, sayı verilmişse o sayı.
    if K_KUME is None:
        secilen_k = onerilen_k
        print(f"K_KUME=None -> silhouette onerisi kullaniliyor: k={secilen_k}")
    else:
        secilen_k = int(K_KUME)
        print(f"K_KUME={secilen_k} (elle secildi); silhouette onerisi k={onerilen_k}")

    # Final model TÜM veride eğitilir.
    final_model = KMeans(n_clusters=secilen_k, n_init=10, random_state=RANDOM_STATE)
    cluster_labels = final_model.fit_predict(X_transformed)
    kume = pd.Series(cluster_labels, index=X.index, name="cluster")

    # --- Küme büyüklükleri ---
    boyut = kume.value_counts().sort_index()
    boyut_tablo = pd.DataFrame({
        "Gozlem sayisi": boyut,
        "Oran (%)": (boyut / boyut.sum() * 100).round(2)
    })
    boyut_tablo.index.name = "cluster"
    boyut_tablo.to_csv(yol("kume_buyuklukleri.csv"))
    print("\nKume buyuklukleri:")
    print(boyut_tablo.to_string())

    # --- Sayısal ortalamalar (orijinal ölçekte; log1p/ölçekleme yalnız kümelemede kullanıldı) ---
    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    sayisal = X.groupby(kume)[numeric_cols].mean()
    sayisal.to_csv(yol("kume_sayisal_ortalamalari.csv"))
    print("\nKume bazinda sayisal ortalamalar:")
    print(sayisal.round(2).to_string())

    # --- Ortalama yaş: age kümelemeye GİRMEZ, yalnız yorum için sonradan birleştirilir ---
    yas = data["age"].groupby(kume).agg(["count", "mean", "median", "std"]).round(2)
    yas.columns = ["Gozlem sayisi", "Ortalama yas", "Medyan yas", "Yas std"]
    yas.to_csv(yol("kume_ortalama_yas.csv"))
    print("\nKume bazinda yas (yalniz yorum icin):")
    print(yas.to_string())

    # --- Kategorik sütunlarda küme içi oransal dağılım ---
    en_sik_satirlari = []
    for col in YORUM_KATEGORIK:
        if col not in X.columns:
            continue
        # Eksik değerler "Bilinmiyor" olarak ayrı bir kategori sayılır.
        degerler = X[col].astype(object).where(X[col].notna(), "Bilinmiyor")
        tablo = pd.crosstab(kume, degerler, normalize="index").round(4)
        tablo.to_csv(yol(f"kume_dagilim_{dosya_adi(col)}.csv"))
        for kume_no, satir in tablo.iterrows():
            for sira, (kategori, oran) in enumerate(
                satir.sort_values(ascending=False).head(3).items(), start=1
            ):
                en_sik_satirlari.append({
                    "cluster": kume_no, "Sutun": col, "Sira": sira,
                    "Kategori": kategori, "Oran": oran
                })
    en_sik = pd.DataFrame(en_sik_satirlari)
    en_sik.to_csv(yol("kume_en_sik_kategoriler.csv"), index=False)
    print("\nHer kumede en sik 3 kategori:")
    for (kume_no, col), g in en_sik.groupby(["cluster", "Sutun"], sort=True):
        ozet = ", ".join(f"{r.Kategori} (%{r.Oran * 100:.0f})" for r in g.itertuples())
        print(f"  kume {kume_no} | {col}: {ozet}")

    # --- PCA ile 2 boyuta indirip kümeleri renkli çizme (yalnız görselleştirme) ---
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pca_sonuc = pca.fit_transform(X_transformed)
    plt.figure(figsize=(7, 6))
    ornek_etiket = cluster_labels[indices]
    for k_no in sorted(set(cluster_labels)):
        maske = ornek_etiket == k_no
        plt.scatter(pca_sonuc[indices][maske, 0], pca_sonuc[indices][maske, 1],
                    s=8, alpha=0.5, label=f"Küme {k_no}")
    plt.xlabel(f"PC1 (%{pca.explained_variance_ratio_[0] * 100:.1f})")
    plt.ylabel(f"PC2 (%{pca.explained_variance_ratio_[1] * 100:.1f})")
    plt.title("Kümelerin PCA ile 2 boyutlu gösterimi")
    plt.legend(markerscale=2)
    plt.tight_layout()
    plt.savefig(yol("kumeleme_pca.png"), dpi=150)
    plt.close()
    print("\nPCA aciklanan varyans orani (PC1, PC2):",
          np.round(pca.explained_variance_ratio_, 4))


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.random.seed(RANDOM_STATE)

    surumleri_yaz()

    data, income_col = load_data()
    veri_tanima(data, income_col)

    run_classification(data, income_col)
    run_regression(data, income_col)
    run_clustering(data, income_col)

    print("\nTum deneyler tamamlandi.")
    print(f"Tablo ve grafikler '{OUTPUT_DIR}' klasorune kaydedildi.")


if __name__ == "__main__":
    main()

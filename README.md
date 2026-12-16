# BMM4111 – Makine Öğrenmesi Dönem Ödevi

Bu proje, **tek bir veri kümesi** üzerinde üç makine öğrenmesi görevini uygular:

| Görev | Hedef | Özellik olarak kullanılmayanlar |
|---|---|---|
| Sınıflandırma | Gelir sınıfı (`class`: `<=50K` / `>50K`) | `age` |
| Regresyon | Yaş (`age`) | gelir sınıfı |
| Kümeleme | Yok (gözetimsiz) | `age` ve gelir sınıfı |

Bir görevin hedefi, diğer görevlerde özellik olarak kullanılmaz.

## Programlama dili

Proje **Python** ile yazılmıştır (pandas, NumPy, scikit-learn, matplotlib). Test edilen sürüm: **Python 3.12**.

## Veri kümesi

UCI Adult / Census Income veri kümesi kullanılır (48.842 gözlem).

- OpenML (kodun indirdiği kaynak, `data_id=1590`): https://www.openml.org/d/1590
- UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/2/adult

İlk çalıştırmada internet bağlantısı gerekir; veriyi elle indirmeniz gerekmez.

### Çıkarılan sütunlar

- **`fnlwgt`**: Kişiye ait bir özellik değil, nüfus sayımındaki *örnekleme ağırlığıdır* (satırın kaç kişiyi temsil ettiği). Bireyin gelirini veya yaşını açıklayan bir değişken olmadığı için çıkarıldı.
- **`education`**: `education-num` ile aynı bilgiyi metin olarak taşıyan kopya sütundur. Aynı bilgiyi iki kez vermemek için çıkarıldı; sıralı sayısal olan `education-num` tutuldu.

Eksik değerler `?` olarak kodlanmıştır; yüklenirken `NaN` yapılır.

## Kurulum ve çalıştırma

```powershell
cd BMM4111_GitHub_Projesi
python -m pip install -r requirements.txt
python main.py
```

Program veriyi indirir, veri tanıma çıktılarını üretir, üç görevi sırayla çalıştırır ve sonuçları `sonuclar/` klasörüne kaydeder. Model eğitimleri nedeniyle çalışma birkaç dakika sürebilir.

## Yöntem

### Veri tanıma (`veri_tanima`)
Betimsel istatistikler, yinelenen satır sayısı, eksik değer sayısı/oranı, hedef sınıf dağılımı (dengesiz: yaklaşık %76 `<=50K`, %24 `>50K`), boxplot ve histogramlar üretilir. `capital-gain` sütununda `99999` özel/üst sınır değeri ve değerlerin büyük çoğunluğunun `0` olması gözlenir.

### 1) Sınıflandırma
- Önce %80 / %20 eğitim-test bölünür (`stratify=y`; sınıflar dengesiz).
- Modeller: **Baseline** (en sık sınıf), **Lojistik Regresyon**, **Random Forest**, **ANN (MLP)**.
- ANN için `GridSearchCV` ile mimari (`(16,)`, `(64,)`, `(128,)`, `(64,32)`) ve `alpha` (`1e-4`, `1.0`) denenir; yalnız eğitim kümesinde, 5 katlı CV ve `f1_macro` ile. Eğitim ve CV skorları `ann_hiperparametre_denemesi.csv` içinde karşılaştırılarak aşırı uyum yorumlanır. Bulunan en iyi ANN sonuç tablosuna girer.
- **Seçim ölçütü: CV F1 macro** (baseline hariç en yüksek). Dengesiz hedefte accuracy yanıltıcı olabileceği için macro F1 ve ayrıca `>50K` sınıfı için precision/recall/F1 raporlanır.
- Karmaşıklık matrisi ve `classification_report` (`digits=4`) seçilen model için üretilir.

### 2) Regresyon
- Modeller: **Baseline** (ortalama), **Ridge** (`alpha=1.0`), **Random Forest**, **ANN (MLP)**.
- **Seçim ölçütü: CV RMSE** (baseline hariç en düşük). Gerçek–tahmin grafiği bu seçilen model için çizilir. Eğitim ve test için MAE, MSE, RMSE, R² ve MAPE raporlanır.

### 3) Kümeleme
- K-Means; `capital-gain` ve `capital-loss` için yalnız kümelemeye özel `log1p` + ölçekleme + One-Hot kodlama.
- k = 2…10 için Inertia (dirsek) ve Silhouette aynı örneklemde hesaplanır, tek grafikte (`kumeleme_k_secimi.png`) çizilir.
- Küme sayısı `main.py` başındaki `K_KUME` ile belirlenir: `None` ise silhouette önerisi kullanılır, sayı yazılırsa o sayı. Final model tüm veride eğitilir.
- Küme yorumu: büyüklükler, sayısal ortalamalar, ortalama yaş (yaş kümelemeye girmez, sonradan birleştirilir) ve kategorik sütunların küme içi dağılımı. PCA ile 2 boyutlu görselleştirme de üretilir.

## Veri sızıntısını önleme

- Sınıflandırma ve regresyonda **önce eğitim/test bölünür**. Eksik değer doldurma, ölçekleme ve kategorik kodlama `Pipeline` içindedir; çapraz doğrulamada her ön işleme adımı yalnız ilgili katın eğitim kısmından öğrenilir.
- **Model ve ayar seçimi yalnız eğitim kümesinde CV ile yapılır** (sınıflandırmada CV F1 macro, regresyonda CV RMSE, ANN için `GridSearchCV`). **Test kümesi yalnızca son raporlamada** kullanılır; hiçbir seçim test sonucuna bakılarak yapılmaz.
- Bir görevin hedefi diğer görevlerde özellik değildir (`age` sınıflandırma ve kümelemede, gelir sınıfı regresyon ve kümelemede yoktur).
- Kümelemedeki `log1p` dönüşümü ayrı bir ön işleme nesnesiyle yapılır; makine öğrenmesi pipeline'ları etkilenmez.
- Tüm rastgele işlemlerde `RANDOM_STATE = 42`; kullanılan sürümler `sonuclar/ortam_surumleri.txt` dosyasına yazılır ve `requirements.txt` içinde sabittir.
- Model uyarıları (ör. MLP `ConvergenceWarning`) gizlenmez.

## Üretilen dosyalar (`sonuclar/`)

**Veri tanıma:** `veri_ornekleri.csv`, `veri_tanima_sayisal_ozet.csv`, `veri_tanima_kategorik_ozet.csv`, `eksik_deger_raporu.csv`, `hedef_sinif_dagilimi.csv`, `hedef_sinif_dagilimi.png`, `sayisal_boxplot.png`, `sayisal_histogram.png`

**Sınıflandırma:** `siniflandirma_sonuclari.csv`, `ann_hiperparametre_denemesi.csv`, `siniflandirma_karmasiklik_matrisi.png` (seçilen model), `siniflandirma_raporu.txt`, `karmasiklik_matrisi_<model>.png` (her model için)

**Regresyon:** `regresyon_sonuclari.csv`, `regresyon_gercek_tahmin.png`

**Kümeleme:** `kumeleme_k_secimi.csv`, `kumeleme_k_secimi.png`, `kumeleme_pca.png`, `kume_buyuklukleri.csv`, `kume_sayisal_ortalamalari.csv`, `kume_ortalama_yas.csv`, `kume_dagilim_<sutun>.csv` (sex, marital_status, occupation, relationship, workclass), `kume_en_sik_kategoriler.csv`

**Ortam:** `ortam_surumleri.txt`

## Önemli akademik not

Ödev raporu el yazısıyla hazırlanmalıdır. Kod çıktılarındaki gerçek metrikleri çalıştırdıktan sonra rapora aktarın ve sözlü savunmada veri bölme, Pipeline, ANN, metrikler ve veri sızıntısını açıklayabilecek durumda olun.

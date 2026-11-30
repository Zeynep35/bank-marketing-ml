# Bank Marketing Prediction

Bu proje, banka pazarlama verilerini kullanarak bir müşterinin vadeli mevduat ürününe abone olup olmayacağını tahmin etmek amacıyla geliştirilmiş uçtan uca bir makine öğrenmesi sınıflandırma projesidir.

Projede veri analizi, veri ön işleme, class imbalance yönetimi, model karşılaştırma, hiperparametre optimizasyonu, model yorumlama, model kaydetme ve temel test süreçleri uygulanmıştır.

Not: Bu proje, makine öğrenmesi sürecini uçtan uca uygulamalı olarak öğrenmek ve portföy amacıyla geliştirilmiştir. Veri analizi, veri ön işleme, model karşılaştırma, değerlendirme, hiperparametre optimizasyonu ve model yorumlama adımları gerçek bir veri seti üzerinde uygulanmıştır.

## Veri Seti

[UCI Bank Marketing Veri Seti](https://archive.ics.uci.edu/dataset/222/bank+marketing)

## Projenin Amacı

Hedef değişken:

```text
abonelik = yes / no
```

Modelin amacı müşteri bilgilerini kullanarak müşterinin abonelik yapıp yapmayacağını tahmin etmektir.

Veri setindeki hedef dağılımı:

```text
no  ≈ %88.48
yes ≈ %11.52
```

Sınıflar dengesiz olduğu için yalnızca accuracy metriğine güvenilmemiştir.

Model değerlendirmesinde özellikle:

- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix

kullanılmıştır.

---

## Veri Seti

Projede UCI Bank Marketing veri setinin 4.521 satırlık sürümü kullanılmıştır.

```text
4521 satır
17 sütun
```

Önemli özelliklerden bazıları:

- yaş
- meslek
- medeni durum
- eğitim
- bakiye
- konut kredisi
- bireysel kredi
- iletişim türü
- kampanya iletişim sayısı
- önceki kampanya bilgileri
- abonelik durumu

---

## Data Leakage Kontrolü

`gorusme_suresi` sütunu modelleme aşamasında özelliklerden çıkarılmıştır.

Bu değişken müşteriye yapılan görüşme tamamlandıktan sonra oluştuğu için gerçek bir tahmin senaryosunda önceden bilinmemektedir.

Bu nedenle:

```python
X = df.drop(columns=["abonelik", "gorusme_suresi"])
```

şeklinde model dışında bırakılmıştır.

Amaç, modelin gerçek hayatta kullanılamayacak bir bilgiden faydalanarak yapay şekilde yüksek performans göstermesini önlemektir.

---

## Exploratory Data Analysis

EDA aşamasında:

- veri boyutu incelendi
- veri tipleri kontrol edildi
- hedef sınıf dağılımı incelendi
- `unknown` kategorileri araştırıldı
- sayısal değişkenlerin özet istatistikleri çıkarıldı
- boxplot ile potansiyel uç değerler incelendi
- abonelik yapan ve yapmayan müşteriler karşılaştırıldı
- kategorik değişkenlerin abonelik oranları incelendi

EDA çalışmaları:

```text
notebooks/01_eda.ipynb
```

dosyasında bulunmaktadır.

### Bazı EDA Bulguları

Abonelik yapan müşterilerde medyan bakiye daha yüksek gözlenmiştir.

```text
abonelik = no  → medyan bakiye ≈ 419.5
abonelik = yes → medyan bakiye ≈ 710
```

Görüşme süresi abonelik yapan müşterilerde belirgin biçimde daha yüksek görünmesine rağmen gerçek tahmin anında bilinmediğinden modele dahil edilmemiştir.

Önceki kampanya sonucu `success` olan müşteriler model tarafından güçlü bir pozitif sinyal olarak değerlendirilmiştir.

---

## Veri Ön İşleme

Sayısal ve kategorik sütunlar otomatik olarak ayrılmıştır.

```python
sayisal_sutunlar = X.select_dtypes(
    include=["int64", "float64"]
).columns

kategorik_sutunlar = X.select_dtypes(
    include=["object"]
).columns
```

### Sayısal Pipeline

```text
SimpleImputer(strategy="median")
↓
StandardScaler()
```

Eksik sayısal değerler medyan ile doldurulur ve sayısal özellikler ölçeklendirilir.

### Kategorik Pipeline

```text
SimpleImputer(strategy="most_frequent")
↓
OneHotEncoder(handle_unknown="ignore")
```

Eksik kategorik değerler en sık görülen kategori ile doldurulur.

Kategorik değişkenler One-Hot Encoding ile modele uygun sayısal forma dönüştürülür.

`handle_unknown="ignore"` sayesinde eğitim verisinde bulunmayan yeni kategoriler tahmin sırasında hata oluşturmaz.

Sayısal ve kategorik preprocessing işlemleri `ColumnTransformer` ile birleştirilmiştir.

---

## Train / Test Ayrımı

Veri:

```text
%80 train
%20 test
```

olarak ayrılmıştır.

Hedef değişken dengesiz olduğu için:

```python
stratify=y
```

kullanılmıştır.

Bu sayede `yes/no` oranlarının train ve test setlerinde benzer kalması sağlanmıştır.

---

## Kullanılan Modeller

Projede iki temel model karşılaştırılmıştır:

- Logistic Regression
- Random Forest

Class imbalance nedeniyle modellerde uygun yerlerde:

```python
class_weight="balanced"
```

kullanılmıştır.

---

## Logistic Regression Sonuçları

Baseline Logistic Regression modeli:

```text
Precision: 0.2237
Recall:    0.6346
F1 Score:  0.3308
ROC-AUC:   0.7350
```

Confusion Matrix:

```text
[[572 229]
 [ 38  66]]
```

Yorum:

```text
572 → doğru no
229 → yanlış yes
38  → kaçırılan yes
66  → doğru yes
```

Model gerçek `yes` müşterilerinin yaklaşık %63.5'ini yakalayabilmiştir.

---

## Random Forest Sonuçları

```text
Precision: 0.7000
Recall:    0.1346
F1 Score:  0.2258
ROC-AUC:   0.7167
```

Random Forest daha yüksek precision üretmiştir ancak gerçek `yes` müşterilerin büyük bölümünü kaçırmıştır.

---

## Model Karşılaştırması

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.2237 | 0.6346 | 0.3308 | 0.7350 |
| Random Forest | 0.7000 | 0.1346 | 0.2258 | 0.7167 |

Bu proje senaryosunda abonelik potansiyeli olan müşterileri yakalamak önemli olduğu için Logistic Regression daha uygun baseline model olarak değerlendirilmiştir.

---

## Hyperparameter Tuning

Logistic Regression için `GridSearchCV` kullanılmıştır.

Denenen parametrelerden bazıları:

```python
parametreler = {
    "model__C": [0.01, 0.1, 1, 10, 100],
    "model__class_weight": [None, "balanced"]
}
```

Model seçimi accuracy yerine `yes` sınıfının F1 skoruna göre yapılmıştır.

En iyi parametreler:

```text
C = 100
class_weight = balanced
```

Cross-validation sırasında elde edilen en iyi ortalama F1 skoru:

```text
≈ 0.326
```

Tuning sonrası test sonuçları:

```text
Precision: 0.2226
Recall:    0.6250
F1 Score:  0.3283
ROC-AUC:   0.7353
```

Tuning sonrasında baseline Logistic Regression modeline kıyasla anlamlı bir performans artışı gözlenmemiştir.

Bu nedenle baseline Logistic Regression pipeline final model olarak korunmuştur.

---

## Model Yorumlama

Logistic Regression katsayıları kullanılarak modelin tahminlerinde hangi özelliklerin daha etkili olduğu incelenmiştir.

`yes` yönünde güçlü bazı özellikler:

```text
önceki kampanya sonucu = success
ay = oct
ay = mar
meslek = retired
ay = dec
iletişim türü = cellular
bireysel kredi = no
meslek = student
```

`no` yönünde güçlü bazı özellikler:

```text
ay = jan
önceki kampanya sonucu = failure
önceki kampanya geçmişi yok
ay = nov
meslek = unemployed
iletişim türü = unknown
ay = may
```

Bu katsayılar modelin tahmin sırasında özelliklere verdiği yönü göstermektedir.

Nedensellik ilişkisi olarak yorumlanmamalıdır.

---

## Model Kaydetme

Eğitilmiş preprocessing + Logistic Regression pipeline birlikte kaydedilmektedir.

```python
joblib.dump(
    model_pipeline,
    MODEL_PATH
)
```

Model:

```text
models/bank_marketing_logistic_pipeline.pkl
```

dosyasına kaydedilir.

Bu sayede:

```text
preprocessing
+
encoding
+
scaling
+
model
```

tek dosyada tekrar kullanılabilir.

---

## Proje Yapısı

```text
bank-marketing-ml/
│
├── data/
│   └── bank.csv
│
├── models/
│   └── bank_marketing_logistic_pipeline.pkl
│
├── notebooks/
│   └── 01_eda.ipynb
│
├── src/
│   ├── preprocess.py
│   ├── train.py
│   └── evaluate.py
│
├── tests/
│   └── test_smoke.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

---

### `src/preprocess.py`

- CSV verisini yükler
- sütun isimlerini düzenler
- `X` ve `y` oluşturur
- leakage riski taşıyan sütunu çıkarır
- train/test split gerçekleştirir
- sayısal ve kategorik preprocessing pipeline oluşturur

### `src/train.py`

- preprocessing sistemini hazırlar
- Logistic Regression pipeline oluşturur
- modeli eğitir
- modeli `.pkl` olarak kaydeder

### `src/evaluate.py`

- kayıtlı modeli yükler
- test verisi üzerinde tahmin üretir
- Precision hesaplar
- Recall hesaplar
- F1 hesaplar
- ROC-AUC hesaplar
- Confusion Matrix oluşturur

---

## Testler

Projeye temel bir smoke test eklenmiştir.

Test:

```text
tests/test_smoke.py
```

dosyasında bulunmaktadır.

Smoke test:

- veri yükleniyor mu?
- train/test oluşturuluyor mu?
- kayıtlı model açılıyor mu?
- model tahmin yapabiliyor mu?
- tahmin sayısı doğru mu?
- tahminler yalnızca `yes/no` sınıflarından mı oluşuyor?

gibi temel kontrolleri gerçekleştirir.

Testleri çalıştırmak için:

```bash
python -m pytest
```

Son doğrulamada:

```text
1 test collected
tests/test_smoke.py .
```

sonucu alınmış ve smoke test başarıyla geçmiştir.

---

## Kurulum

Projeyi klonladıktan sonra sanal ortam oluşturun:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Bağımlılıkları yükleyin:

```bash
python -m pip install -r requirements.txt
```

---

## Model Eğitimi

Proje kök dizininde:

```bash
python src/train.py
```

çalıştırın.

Başarılı eğitim sonucunda:

```text
Model başarıyla eğitildi ve kaydedildi.
```

mesajı görüntülenir.

---

## Model Değerlendirme

```bash
python src/evaluate.py
```

çalıştırın.

Doğrulanmış çıktı:

```text
Precision: 0.22372881355932203
Recall: 0.6346153846153846
F1: 0.3308270676691729
ROC-AUC: 0.735006722366273

Confusion Matrix:
[[572 229]
 [ 38  66]]
```

---

## Kullanılan Teknolojiler

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Jupyter Notebook
- Pytest

---

## Bu Projede Uygulanan Konular

- Exploratory Data Analysis
- Data Cleaning
- Data Leakage
- Class Imbalance
- Train/Test Split
- Stratified Split
- SimpleImputer
- StandardScaler
- One-Hot Encoding
- ColumnTransformer
- Pipeline
- Logistic Regression
- Random Forest
- Precision
- Recall
- F1 Score
- Confusion Matrix
- ROC-AUC
- GridSearchCV
- Hyperparameter Tuning
- Model Interpretation
- Model Serialization
- Smoke Testing

---

## Sonuç

Bu projede dengesiz sınıf dağılımına sahip gerçek bir classification problemi üzerinde uçtan uca makine öğrenmesi workflow'u uygulanmıştır.

Random Forest modeli yüksek precision üretmesine rağmen düşük recall nedeniyle abonelik potansiyeli olan müşterilerin büyük bölümünü kaçırmıştır.

Logistic Regression modeli ise daha yüksek Recall, F1 ve ROC-AUC değerleri sağlamıştır.

Hyperparameter tuning anlamlı bir performans artışı sağlamadığı için baseline Logistic Regression pipeline final model olarak seçilmiştir.

Model preprocessing adımlarıyla birlikte kaydedilmiş, ayrı eğitim/değerlendirme scriptleri oluşturulmuş ve temel smoke test ile proje akışı doğrulanmıştır.
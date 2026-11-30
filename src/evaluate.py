#model ne kadar iyi çalışıyor?

import joblib ## Kaydedilmiş .pkl modelini tekrar yüklemek için kullanıyoruz.
from pathlib import Path

# Modelin performansını ölçmek için gerekli metrikleri içe aktarıyoruz.
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# Kendi preprocess.py dosyamızdaki veri yükleme ve hazırlama fonksiyonlarını alıyoruz.
from preprocess import (
    load_data,
    prepare_data
)


# Kullanacağımız veri setinin yolu.
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "bank.csv"

# Daha önce eğitip kaydettiğimiz modelin yolu.
MODEL_PATH = BASE_DIR / "models" / "bank_marketing_logistic_pipeline.pkl"


# CSV dosyasını okur ve sütun isimlerini Türkçeleştirir.
df = load_data(DATA_PATH)


# Veriyi X/y olarak ayırır ve train/test setlerini oluşturur.
# Burada değerlendirme için özellikle X_test ve y_test lazım.
X_train, X_test, y_train, y_test = prepare_data(df)


# Kaydedilmiş modeli diskteki .pkl dosyasından tekrar yükler.
model = joblib.load(MODEL_PATH)


# Model, daha önce görmediği X_test verileri için yes/no tahmini üretir.
tahminler = model.predict(X_test)


# Modelin "yes" dediği müşterilerin gerçekten kaçının yes olduğunu ölçer.
precision = precision_score(
    y_test,
    tahminler,
    pos_label="yes"
)


# Gerçekte yes olan müşterilerin kaçını modelin yakalayabildiğini ölçer.
recall = recall_score(
    y_test,
    tahminler,
    pos_label="yes"
)


# Precision ve recall arasında dengeli tek bir skor üretir.
f1 = f1_score(
    y_test,
    tahminler,
    pos_label="yes"
)


# Modelin sadece yes/no kararını değil,
# her sınıf için verdiği olasılıkları alır.
olasiliklar = model.predict_proba(X_test)


# İkinci sütundaki "yes" sınıfının olasılıklarını seçer.
yes_olasiliklari = olasiliklar[:, 1]


# ROC-AUC için hedefi:
# yes -> 1
# no  -> 0
# şekline dönüştürür.
y_test_binary = (y_test == "yes").astype(int)


# Modelin yes ve no sınıflarını genel olarak ne kadar iyi ayırdığını ölçer.
roc_auc = roc_auc_score(
    y_test_binary,
    yes_olasiliklari
)


# Modelin kaç tane doğru/yanlış yes-no tahmini yaptığını tablo halinde gösterir.
cm = confusion_matrix(
    y_test,
    tahminler
)


# Hesapladığımız bütün sonuçları ekrana yazdırır.
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)
print("ROC-AUC:", roc_auc)

print("\nConfusion Matrix:")
print(cm)

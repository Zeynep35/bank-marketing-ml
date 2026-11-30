## veriyi hazırlar // CSV oku → sütunları Türkçeleştir → X/y oluştur → train/test böl → preprocessing oluştur.

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


#CSV'yi yükler ve sütun isimlerini düzenler
def load_data(file_path): 
    df = pd.read_csv(file_path, sep=";")

    df = df.rename(columns={
        "age": "yas",
        "job": "meslek",
        "marital": "medeni_durum",
        "education": "egitim",
        "default": "kredi_temerrudu",
        "balance": "bakiye",
        "housing": "konut_kredisi",
        "loan": "bireysel_kredi",
        "contact": "iletisim_turu",
        "day": "gun",
        "month": "ay",
        "duration": "gorusme_suresi",
        "campaign": "kampanya_iletisim_sayisi",
        "pdays": "onceki_kampanyadan_gecen_gun",
        "previous": "onceki_iletisim_sayisi",
        "poutcome": "onceki_kampanya_sonucu",
        "y": "abonelik"
    })

    return df


#X/y + train/test oluşturur
def prepare_data(df):
    # Görüşme süresi tahmin anında bilinmediği için modelden çıkarıyoruz.
    X = df.drop(columns=["abonelik", "gorusme_suresi"])
    y = df["abonelik"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


#sayısal ve kategorik preprocessing oluşturur
def create_preprocessor(X):
    sayisal_sutunlar = X.select_dtypes(
        include=["int64", "float64"]
    ).columns

    kategorik_sutunlar = X.select_dtypes(
        include=["object"]
    ).columns

    sayisal_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    kategorik_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("sayisal", sayisal_pipeline, sayisal_sutunlar),
        ("kategorik", kategorik_pipeline, kategorik_sutunlar)
    ])

    return preprocessor
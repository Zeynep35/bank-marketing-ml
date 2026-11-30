# modeli eğitir ve kaydeder

import joblib

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from pathlib import Path

from preprocess import (
    load_data,
    prepare_data,
    create_preprocessor
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "bank.csv"
MODEL_PATH = BASE_DIR / "models" / "bank_marketing_logistic_pipeline.pkl"

print("DATA_PATH:", DATA_PATH)
print("Dosya var mı:", DATA_PATH.exists())


df = load_data(DATA_PATH)  ##veriyi yükleme

X_train, X_test, y_train, y_test = prepare_data(df) ## train/test ayırma

preprocessor = create_preprocessor(X_train) ## preprocessing oluşturma


model_pipeline = Pipeline([
    ("preprocessor", preprocessor),

    ("model", LogisticRegression( ## Logistic Regression ekleme
        class_weight="balanced",
        max_iter=1000
    ))
])


model_pipeline.fit( #eğitim 
    X_train,
    y_train
)


joblib.dump(  #modeli kaydetme
    model_pipeline,
    MODEL_PATH
)


print("Model başarıyla eğitildi ve kaydedildi.")
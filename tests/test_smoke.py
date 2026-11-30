import joblib

from src.preprocess import load_data, prepare_data


def test_pipeline_smoke():
    df = load_data("data/bank.csv")

    X_train, X_test, y_train, y_test = prepare_data(df)

    model = joblib.load(
        "models/bank_marketing_logistic_pipeline.pkl"
    )

    tahminler = model.predict(X_test)

    assert len(tahminler) == len(y_test)
    assert set(tahminler).issubset({"yes", "no"})
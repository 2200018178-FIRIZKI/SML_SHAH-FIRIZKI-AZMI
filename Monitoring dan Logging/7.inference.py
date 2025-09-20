import pandas as pd
import joblib

def predict(input_data, model_path):
    model = joblib.load(model_path)
    return model.predict(input_data)

if __name__ == "__main__":
    # Contoh penggunaan
    df = pd.read_csv('Y:/SML_SHAH FIRIZKI AZMI/preprocessing/WA_Fn-UseC_-Telco-Customer-Churn_preprocessed.csv')
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)
    X = df.drop('Churn', axis=1)
    print(predict(X.head(), 'Y:/SML_SHAH FIRIZKI AZMI/mlruns/0/1c1d0bec8273486295faa5f4ac672a02/artifacts/model/model.pkl'))

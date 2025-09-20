import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def preprocess_telco_churn(input_csv, output_csv=None):
    """
    Preprocessing otomatis untuk dataset Telco Customer Churn.
    Args:
        input_csv (str): Path ke file CSV mentah.
        output_csv (str, optional): Path untuk menyimpan hasil preprocessing.
    Returns:
        pd.DataFrame: Data yang sudah diproses dan siap dilatih.
    """
    df = pd.read_csv(input_csv)
    # 1. Drop duplikat
    df = df.drop_duplicates()
    # 2. Handle missing values pada TotalCharges
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)
    # 3. Encoding data kategorikal
    le = LabelEncoder()
    for col in ['gender','Partner','Dependents','PhoneService','MultipleLines','InternetService','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies','Contract','PaperlessBilling','PaymentMethod','Churn']:
        df[col] = le.fit_transform(df[col])
    # 4. Normalisasi fitur numerik
    scaler = StandardScaler()
    df[['tenure','MonthlyCharges','TotalCharges']] = scaler.fit_transform(df[['tenure','MonthlyCharges','TotalCharges']])
    if output_csv:
        df.to_csv(output_csv, index=False)
    return df

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Preprocessing otomatis Telco Customer Churn")
    parser.add_argument("--input", required=True, help="Path ke file CSV mentah")
    parser.add_argument("--output", required=True, help="Path hasil preprocessing")
    args = parser.parse_args()
    preprocess_telco_churn(args.input, args.output)

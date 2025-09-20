import pandas as pd
import mlflow
import dagshub
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

dagshub.init(repo_owner='2200018178', repo_name='Workflow-CI_SHAH-FIRIZKI-AZMI', mlflow=True)
df = pd.read_csv('Y:/SML_SHAH FIRIZKI AZMI/Workflow-CI/MLProject/namadataset_preprocessing/WA_Fn-UseC_-Telco-Customer-Churn_preprocessed.csv')
if 'customerID' in df.columns:
    df = df.drop('customerID', axis=1)
X = df.drop('Churn', axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5]
}

rf = RandomForestClassifier(random_state=42)
gs = GridSearchCV(rf, param_grid, cv=3, scoring='accuracy')

with mlflow.start_run():
    gs.fit(X_train, y_train)
    best_model = gs.best_estimator_
    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    mlflow.log_param('best_params', gs.best_params_)
    mlflow.log_metric('accuracy', acc)
    mlflow.log_metric('f1_score', f1)
    mlflow.log_metric('precision', precision)
    mlflow.log_metric('recall', recall)
    print(f"Best Params: {gs.best_params_}")
    print(f"Accuracy: {acc}")
    print(f"F1 Score: {f1}")
    print(f"Precision: {precision}")
    print(f"Recall: {recall}")
    input_example = np.array([X_test.iloc[0]])
    mlflow.sklearn.log_model(best_model, "model", input_example=input_example)

import os

RANDOM_STATE = 42
TEST_SIZE = 0.20

ID_COL = 'customerID'
TARGET = 'Churn'

NUMERIC_FEATURES = ['tenure', 'MonthlyCharges', 'TotalCharges']

CATEGORICAL_FEATURES = [
    'gender', 'SeniorCitizen', 'Partner', 'Dependents',
    'PhoneService', 'MultipleLines', 'InternetService',
    'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
    'TechSupport', 'StreamingTV', 'StreamingMovies',
    'Contract', 'PaperlessBilling', 'PaymentMethod'
]

MODEL_DIR = 'models'
MODEL_FILE = 'churn_pipeline.joblib'

MODEL_NAME = 'CustomerChurnModel'
MODEL_ALIAS = 'candidate'
RISK_THRESHOLD_MEDIUM = 0.4
RISK_THRESHOLD_HIGH = 0.7

# Version de la aplicacion (la define el build de Docker, "dev" en local)
APP_VERSION = os.getenv("APP_VERSION", "dev")


import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from xgboost import XGBRegressor


# =====================================
# 1. PATHS
# =====================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "dataset", "processed", "kolkata_cleaned.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "ml", "saved_models")

os.makedirs(MODEL_DIR, exist_ok=True)


# =====================================
# 2. LOAD DATA
# =====================================

df = pd.read_csv(DATA_PATH)

features = [
    "Location",
    "Property_Type",
    "Configuration",
    "Total_Area",
    "Baths",
    "Balcony"
]

X = df[features]
y = df["Price_INR"]

categorical_features = [
    "Location",
    "Property_Type",
    "Configuration",
    "Balcony"
]

numerical_features = [
    "Total_Area",
    "Baths"
]


# =====================================
# 3. TRAIN-TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# =====================================
# 4. PREPROCESSOR
# =====================================

def create_preprocessor():

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    numerical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    return ColumnTransformer([
        ("categorical", categorical_transformer, categorical_features),
        ("numerical", numerical_transformer, numerical_features)
    ])


# =====================================
# 5. MODELS
# =====================================

models = {

    "linear_regression": LinearRegression(),

    "random_forest": RandomForestRegressor(
        n_estimators=400,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "xgboost": XGBRegressor(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.04,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )
}


# =====================================
# 6. TRAIN AND SAVE
# =====================================

for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    model_path = os.path.join(
        MODEL_DIR,
        f"{name}.joblib"
    )

    joblib.dump(pipeline, model_path)

    print("Saved:", model_path)


# =====================================
# 7. SAVE FEATURE INFORMATION
# =====================================

metadata = {
    "features": features,
    "target": "Price_INR",
    "training_records": len(X_train),
    "testing_records": len(X_test)
}

metadata_path = os.path.join(
    MODEL_DIR,
    "model_metadata.joblib"
)

joblib.dump(metadata, metadata_path)

print("\n========== MODEL SAVING COMPLETED ==========")

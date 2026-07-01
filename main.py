import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    root_mean_squared_error,
    mean_absolute_error,
    r2_score,
)

# =====================================================
# Configuration
# =====================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20

# =====================================================
# Project Paths
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "data", "housing.csv")
INPUT_PATH = os.path.join(BASE_DIR, "data", "input.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "data", "output.csv")

MODEL_FILE = os.path.join(BASE_DIR, "models", "model.pkl")
PIPELINE_FILE = os.path.join(BASE_DIR, "models", "pipeline.pkl")

# Create folders automatically if they don't exist
os.makedirs(os.path.dirname(MODEL_FILE), exist_ok=True)
os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)


def build_pipeline(num_attributes, cat_attributes):
    """
    Creates the preprocessing pipeline.

    Numerical Features:
        • Missing value imputation
        • Standardization

    Categorical Features:
        • One-Hot Encoding

    Returns
    -------
    ColumnTransformer
        Complete preprocessing pipeline.
    """

    # Numerical pipeline
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical pipeline
    cat_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Complete preprocessing pipeline
    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attributes),
        ("cat", cat_pipeline, cat_attributes)
    ])

    return full_pipeline


# =====================================================
# Train Machine Learning Model
# =====================================================

if not (
    os.path.exists(MODEL_FILE)
    and os.path.exists(PIPELINE_FILE)
):

    # Load dataset
    housing = pd.read_csv(DATA_PATH)

    # Create stratified train/test split
    housing["income_cat"] = pd.cut(
        housing["median_income"],
        bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
        labels=[1, 2, 3, 4, 5]
    )

    split = StratifiedShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    for train_index, test_index in split.split(housing, housing["income_cat"]):

        housing.loc[test_index] \
            .drop("income_cat", axis=1) \
            .to_csv(INPUT_PATH, index=False)

        housing = housing.loc[train_index].drop("income_cat", axis=1)

    # Separate features and labels
    housing_features = housing.drop("median_house_value", axis=1)
    housing_labels = housing["median_house_value"].copy()

    # Separate numerical and categorical columns
    num_attributes = housing_features.drop(
        "ocean_proximity",
        axis=1
    ).columns.tolist()

    cat_attributes = ["ocean_proximity"]

    # Build preprocessing pipeline
    pipeline = build_pipeline(
        num_attributes,
        cat_attributes
    )

    housing_prepared = pipeline.fit_transform(housing_features)

    # Train model
    model = RandomForestRegressor(
        random_state=RANDOM_STATE
    )

    model.fit(
        housing_prepared,
        housing_labels
    )

    # =====================================================
    # Training Performance
    # =====================================================

    train_predictions = model.predict(housing_prepared)

    rmse = root_mean_squared_error(
        housing_labels,
        train_predictions
    )

    mae = mean_absolute_error(
        housing_labels,
        train_predictions
    )

    r2 = r2_score(
        housing_labels,
        train_predictions
    )

    print("\n" + "=" * 60)
    print("📊 Training Performance")
    print("=" * 60)
    print(f"RMSE : {rmse:.2f}")
    print(f"MAE  : {mae:.2f}")
    print(f"R²   : {r2:.4f}")
    print("=" * 60)

    # Save model and pipeline
    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)

    print("\n" + "=" * 60)
    print("✅ Model training completed successfully!")
    print(f"📁 Model saved to    : {MODEL_FILE}")
    print(f"📁 Pipeline saved to : {PIPELINE_FILE}")
    print("=" * 60)


# =====================================================
# Predict on New Input Data
# =====================================================

else:

    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

    input_data = pd.read_csv(INPUT_PATH)

    transformed_input = pipeline.transform(input_data)

    predictions = model.predict(transformed_input)

    input_data["median_house_value"] = predictions

    input_data.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n" + "=" * 60)
    print("✅ Predictions completed successfully!")
    print(f"📁 Output saved to : {OUTPUT_PATH}")
    print("=" * 60)
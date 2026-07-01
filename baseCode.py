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

# DATA_PATH = "data/housing.csv"
# INPUT_PATH = "data/input.csv"
# OUTPUT_PATH = "data/output.csv"

# MODEL_FILE = "models/model.pkl"
# PIPELINE_FILE = "models/pipeline.pkl"
# Base directory of this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data paths
DATA_PATH = os.path.join(BASE_DIR, "data", "housing.csv")
INPUT_PATH = os.path.join(BASE_DIR, "data", "input.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "data", "output.csv")

# Model paths
MODEL_FILE = os.path.join(BASE_DIR, "models", "model.pkl")
PIPELINE_FILE = os.path.join(BASE_DIR, "models", "pipeline.pkl")

# Ensure folders exist
os.makedirs(os.path.dirname(MODEL_FILE), exist_ok=True)
os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)



def build_pipeline(num_attributes, cat_attributes):
    # for numerical columns
    num_pipeline = Pipeline([
    ("imputer" , SimpleImputer(strategy="median")),
    ("scaler" , StandardScaler())
    ])


    # for categorical columns
    cat_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Construct the full pipeline
    full_pipeline = ColumnTransformer([
        ("num", num_pipeline , num_attributes),
        ("cat", cat_pipeline , cat_attributes)
    ]) 

    return full_pipeline

if not os.path.exists(MODEL_FILE):
    # Lets Train the model
    housing = pd.read_csv(DATA_PATH)

    #Create a stratifies test set 
    housing["income_cat"] = pd.cut(housing["median_income"],
                                bins=[0.0,1.5,3.0,4.5,6.0,np.inf],
                                labels=[1,2,3,4,5])

    split = StratifiedShuffleSplit(n_splits = 1 , test_size = 0.2 , random_state = 42)

    for train_index, test_index in split.split(housing, housing["income_cat"]):
        housing.loc[test_index].drop("income_cat",axis=1).to_csv(INPUT_PATH , index=False)
        housing= housing.loc[train_index].drop("income_cat", axis=1)


    # Separate  labels and features
    housing_features = housing.drop("median_house_value", axis=1)
    housing_labels = housing["median_house_value"].copy()

    # seprate numerical and categorical columns
    num_attributes = housing_features.drop("ocean_proximity" , axis=1).columns.tolist()
    cat_attributes = ["ocean_proximity"]
    
    pipeline = build_pipeline(num_attributes, cat_attributes)
    # print(housing_features)
    housing_prepared = pipeline.fit_transform(housing_features)
    # print(housing_prepared)

    model = RandomForestRegressor(random_state=42)
    model.fit(housing_prepared, housing_labels)

    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)

    print("=" * 60)
    print("✅ Model training completed successfully!")
    print(f"Model saved to: {MODEL_FILE}")
    print(f"Pipeline saved to: {PIPELINE_FILE}")
    print("=" * 60)

else:
    # Lets do inference
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

    input_data = pd.read_csv(INPUT_PATH)
    transformed_input = pipeline.transform(input_data)
    predictions = model.predict(transformed_input)
    input_data['median_house_value'] = predictions

    input_data.to_csv(OUTPUT_PATH , index=False)
    print("=" * 60)
    print("✅ Predictions completed successfully!")
    print(f"Output saved to: {OUTPUT_PATH}")
    print("=" * 60)

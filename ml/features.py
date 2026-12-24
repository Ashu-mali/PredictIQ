"""Only measurements available at inference time enter the model."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

RAW = ["type", "air_temperature", "process_temperature", "rotational_speed", "torque", "tool_wear"]
NUM = RAW[1:]
ENGINEERED = ["temperature_gap", "shaft_power_w", "wear_torque"]
RENAME = {"Type":"type", "Air temperature [K]":"air_temperature", "Process temperature [K]":"process_temperature", "Rotational speed [rpm]":"rotational_speed", "Torque [Nm]":"torque", "Tool wear [min]":"tool_wear"}
TARGET = "Machine failure"
FORBIDDEN = ["UDI","Product ID",TARGET,"TWF","HDF","PWF","OSF","RNF"]

class SensorFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        x = pd.DataFrame(X).loc[:, RAW].copy()
        x["temperature_gap"] = x.process_temperature - x.air_temperature
        x["shaft_power_w"] = x.rotational_speed * np.pi * 2 / 60 * x.torque
        x["wear_torque"] = x.tool_wear * x.torque
        return x
    def get_feature_names_out(self, input_features=None):
        return np.array(RAW + ENGINEERED, dtype=object)

def make_pipeline(model):
    prep = ColumnTransformer([
        ("sensor", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUM+ENGINEERED),
        ("quality", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), ["type"])
    ], verbose_feature_names_out=False)
    return Pipeline([("features", SensorFeatures()), ("prep", prep), ("model", model)])

def load_data(path):
    d = pd.read_csv(path, encoding="utf-8-sig").sort_values("UDI").reset_index(drop=True)
    if d.UDI.duplicated().any() or not set(d[TARGET].unique()).issubset({0,1}):
        raise ValueError("Unexpected UDI or target values")
    x = d.rename(columns=RENAME).loc[:,RAW]
    y = d[TARGET].astype(int)
    if not set(x.type.unique()).issubset({"L","M","H"}):
        raise ValueError("Unexpected product type")
    return d,x,y

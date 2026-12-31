# Reference solution for the B6.3 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import pickle

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class Clock(BaseEstimator, TransformerMixin):
    def __init__(self, period=24):
        self.period = period

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def transform(self, X):
        angle = 2 * np.pi * np.asarray(X, dtype=float) / self.period
        return np.column_stack([np.sin(angle), np.cos(angle)])


def build_preparer(numbers, categories, hours):
    return ColumnTransformer([
        ("numbers", Pipeline([("fill", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())]), numbers),
        ("categories", Pipeline([("fill", SimpleImputer(strategy="constant", fill_value="unknown")),
                                 ("encode", OneHotEncoder(handle_unknown="ignore"))]), categories),
        ("hours", Clock(24), hours),
    ])


def build_model(preparer, estimator):
    return Pipeline([("prepare", preparer), ("model", estimator)])


def cv_error(pipe, X, y):
    folds = KFold(5, shuffle=True, random_state=0)
    return float(-cross_val_score(pipe, X, y, cv=folds, scoring="neg_root_mean_squared_error").mean())


def tune(pipe, grid, X, y):
    folds = KFold(5, shuffle=True, random_state=0)
    return GridSearchCV(pipe, grid, cv=folds, scoring="neg_root_mean_squared_error").fit(X, y)


def pack(pipe):
    return pickle.dumps(pipe)


def predict_packed(data, X):
    return pickle.loads(data).predict(X)

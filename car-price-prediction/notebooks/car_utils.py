import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class InvalidValueCleaner(BaseEstimator, TransformerMixin):
    # Stateless cleaner: replaces impossible values by NaN (imputation is learned later, on the training data only)

    def __init__(self, year_range=(1990, 2025), mpg_range=(5, 250)):
        self.year_range = year_range
        self.mpg_range = mpg_range

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        return self

    def transform(self, X):
        X = X.copy()
        if "year" in X.columns:
            X.loc[~X["year"].between(*self.year_range), "year"] = np.nan
        if "engineSize" in X.columns:
            zero = X["engineSize"] == 0
            if "fuelType" in X.columns:
                zero = zero & (X["fuelType"] != "Electric")
            X.loc[zero, "engineSize"] = np.nan
        if "mpg" in X.columns:
            X.loc[~X["mpg"].between(*self.mpg_range), "mpg"] = np.nan
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_in_, dtype=object)

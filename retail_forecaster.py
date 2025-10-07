import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib, warnings, os

warnings.filterwarnings("ignore")


class RetailForecaster:
    """
    All-in-one forecaster:
      - date column
      - target column
      - categorical columns (one-hot)
      - numeric columns
      - automatic time features
      - optional lag / rolling features
    """

    def __init__(self):
        self.pipe = None
        self.date_col = None
        self.target_col = None
        self.cat_cols = []
        self.num_cols = []
        self.lag_features = True
        self.is_trained = False
        self.metrics = {}

    # -------------------------------  API  -------------------------------
    def configure(
        self,
        date_col: str,
        target_col: str,
        cat_cols: list = None,
        num_cols: list = None,
        lag_features: bool = True,
    ):
        self.date_col = date_col
        self.target_col = target_col
        self.cat_cols = cat_cols or []
        self.num_cols = num_cols or []
        self.lag_features = lag_features

    # ---------------------------  preprocessing  -------------------------
    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df[self.date_col] = pd.to_datetime(df[self.date_col])
        df = df.sort_values(self.date_col).reset_index(drop=True)

        df["dow"] = df[self.date_col].dt.dayofweek
        df["month"] = df[self.date_col].dt.month
        df["quarter"] = df[self.date_col].dt.quarter
        df["year"] = df[self.date_col].dt.year
        df["is_wknd"] = (df["dow"] >= 5).astype(int)
        return df

    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.lag_features or self.target_col not in df.columns:
            return df
        df = df.copy()
        df["lag1"] = df[self.target_col].shift(1)
        df["lag7"] = df[self.target_col].shift(7)
        df["roll7"] = (
            df[self.target_col].shift(1).rolling(window=7, min_periods=1).mean()
        )
        return df

    def _build_feature_list(self, df: pd.DataFrame) -> list:
        base = (
            self.num_cols
            + self.cat_cols
            + ["dow", "month", "quarter", "year", "is_wknd"]
        )
        if self.lag_features:
            base += [c for c in df.columns if c.startswith(("lag", "roll"))]
        return [c for c in base if c in df.columns]

    # ------------------------------  train  ------------------------------
    def train(self, df: pd.DataFrame) -> dict:
        if self.date_col is None or self.target_col is None:
            raise ValueError("configure() must be called before train()")

        df = self._add_time_features(df)
        df = self._add_lag_features(df)
        df = df.dropna(subset=[self.target_col])

        if df.empty:
            raise ValueError("No valid rows after preprocessing")

        y = df[self.target_col]
        X = df[self._build_feature_list(df)]

        # transformers
        numeric_tf = Pipeline(
            steps=[("impute", SimpleImputer(strategy="median"))]
        )
        categorical_tf = Pipeline(
            steps=[
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore")),
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_tf, self.num_cols),
                ("cat", categorical_tf, self.cat_cols),
                ("time", "passthrough", ["dow", "month", "quarter", "year", "is_wknd"]),
                (
                    "lag",
                    "passthrough",
                    [c for c in X.columns if c.startswith(("lag", "roll"))],
                ),
            ],
            remainder="drop",
        )

        model = RandomForestRegressor(
            n_estimators=300, max_depth=None, random_state=42, n_jobs=-1
        )

        self.pipe = Pipeline(steps=[("prep", preprocessor), ("model", model)])
        self.pipe.fit(X, y)

        # validation metrics (last 20 %)
        split = int(len(X) * 0.8)
        pred = self.pipe.predict(X.iloc[split:])
        self.metrics = {
            "mae": mean_absolute_error(y.iloc[split:], pred),
            "rmse": np.sqrt(mean_squared_error(y.iloc[split:], pred)),
            "train_samples": len(X),
        }
        self.is_trained = True
        return self.metrics

    # -----------------------------  predict  -----------------------------
    def forecast(self, context_df: pd.DataFrame, periods: int = 1) -> list:
        if not self.is_trained:
            raise ValueError("Model must be trained before forecasting")

        context_df = self._add_time_features(context_df)
        current_df = context_df.copy()
        preds = []

        last_date = current_df[self.date_col].max()

        for i in range(1, periods + 1):
            next_date = last_date + timedelta(days=1)
            new_row = current_df.iloc[[-1]].copy()
            new_row[self.date_col] = next_date

            new_row = self._add_time_features(new_row)
            new_row = self._add_lag_features(new_row)

            X = new_row[self._build_feature_list(new_row)]
            y_hat = float(self.pipe.predict(X)[0])
            preds.append(y_hat)

            # append so next lag is correct
            new_row[self.target_col] = y_hat
            current_df = pd.concat([current_df, new_row], ignore_index=True)
            last_date = next_date

        return preds

    # --------------------------  save / load  ----------------------------
    def save(self, path: str):
        joblib.dump(self, path)

    @staticmethod
    def load(path: str):
        return joblib.load(path)
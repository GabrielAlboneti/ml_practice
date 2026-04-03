import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline


def import_dataset(dataset_path: str):
    dataset = pd.read_csv(dataset_path)

    X = dataset.drop(["Unnamed: 0", "price"], axis=1)
    y = dataset["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return X_train, X_test, y_train, y_test


class MyImputerMixin(BaseEstimator, TransformerMixin):
    def __init__(self) -> None:
        super().__init__()

        self.cat_imputer = SimpleImputer(strategy="most_frequent")

    def fit(self, X, y=None):
        self.cat_imputer.fit(X[["cut"]])

        return self

    def transform(self, X: pd.DataFrame):

        X[["cut"]] = self.cat_imputer.transform(X[["cut"]])  # type:ignore
        X[["color", "clarity"]] = X[["color", "clarity"]].fillna("Missing")

        return X

    def fit_transform(self, X, y=None, **fit_params):
        return super().fit_transform(X, y, **fit_params)


class MyOutlierMixin(BaseEstimator, TransformerMixin):
    def __init__(self) -> None:
        super().__init__()
        self._lower_bounds = []
        self._upper_bounds = []

    def fit(self, X, y=None):

        # A pipeline always feeds a np matrix, NOT a Dataframe, to the function
        for i in range(X.shape[1]):
            Q1 = np.quantile(X[:, i], 0.25)
            Q3 = np.quantile(X[:, i], 0.75)

            IQR = Q3 - Q1

            self._lower_bounds.append(Q1 - IQR * 1.5)
            self._upper_bounds.append(Q3 + IQR * 1.5)

        return self

    def transform(self, X):

        for i in range(X.shape[1]):
            X[i] = np.where((X[i] < self._lower_bounds[i]), self._lower_bounds[i], X[i])
            X[i] = np.where((X[i] > self._upper_bounds[i]), self._upper_bounds[i], X[i])

        return X

    def fit_transform(self, X, y=None, **fit_params):
        return super().fit_transform(X, y, **fit_params)


if __name__ == "__main__":
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from xgboost import XGBRegressor

    X_train, X_test, y_train, y_test = import_dataset(
        "./machine learning practice/diamonds.csv"
    )

    num_columns = X_train.select_dtypes(include=["float64"]).columns.tolist()
    cat_columns = X_train.select_dtypes(include=["str"]).columns.tolist()

    num_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("outlier", MyOutlierMixin()),
            ("scaler", StandardScaler()),
        ]
    )

    cat_pipeline = Pipeline(
        [
            ("imputer", MyImputerMixin()),
            ("encoding", OneHotEncoder()),
        ]
    )

    preprocessor = ColumnTransformer(
        [
            ("num", num_pipeline, num_columns),
            ("cat", cat_pipeline, cat_columns),
        ]
    )

    full_pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("regressor", XGBRegressor()),
        ]
    )

    # full_pipeline.fit(X_train, y_train)

    # print(f"Best score: {full_pipeline.score(X_test, y_test):.3f}")

    parameters = {
        # max_depth: higher = more variance + more risk of overfitting
        # max_depth: higher = more conservative with the splits = less risk of overfitting
        "regressor__max_depth": [3, 4, 5],
        "regressor__n_estimators": [125, 150, 175],
        "regressor__min_child_weight": [1, 3, 7, 10],
    }

    grid_search = GridSearchCV(full_pipeline, parameters, scoring="r2")
    grid_search.fit(X_train, y_train)

    print(f"Best score: {grid_search.best_score_:.5f}")
    print(f"Best parameters: {grid_search.best_params_}")

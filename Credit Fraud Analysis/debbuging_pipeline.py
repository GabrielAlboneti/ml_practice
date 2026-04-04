import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


class MyOutlierMixin(BaseEstimator, TransformerMixin):
   def __init__(self) -> None:
      super().__init__()
      self._lower_bounds = []
      self._upper_bounds = []

   def fit(self, X, y=None):
      for i in range(X.shape[1] - 1):
         Q1 = np.quantile(X[i], 0.25)
         Q3 = np.quantile(X[i], 0.75)

         IQR = Q3 - Q1

         lower_bound = Q1 - IQR * 1.5
         upper_bound = Q3 + IQR * 1.5

         self._lower_bounds.append(lower_bound)
         self._upper_bounds.append(upper_bound)

      return self

   def transform(self, X):
      for i in range(X.shape[1] - 1):
         lower_bound = self._lower_bounds[i]
         upper_bound = self._upper_bounds[i]

         X[i] = np.where((X[i] < lower_bound), lower_bound, X[i])
         X[i] = np.where((X[i] > upper_bound), upper_bound, X[i])

      return X

   def fit_transform(self, X, y=None, **fit_params):
      return super().fit_transform(X, y, **fit_params)


if __name__ == "__main__":
   # Always remember to use column transformer when preprocessing data
   preprocessing = ColumnTransformer((("outlier", MyOutlierMixin),))

   forest_pipeline = Pipeline(
      (
         ("preprocessing", preprocessing),
         ("classifier", RandomForestClassifier),
      )
   )

   df = pd.read_csv("./Credit Fraud Analysis/credit_card.csv")

   X = df.drop(["Time", "Class"], axis=1)
   y = df["Class"]

   X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

   forest_pipeline.fit(X_train, y_train)

   print(forest_pipeline.score(X_test))

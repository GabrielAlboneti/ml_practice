import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, make_scorer, recall_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


class MyOutlierMixin(BaseEstimator, TransformerMixin):
   def __init__(self) -> None:
      super().__init__()
      self._lower_bounds = []
      self._upper_bounds = []

   def fit(self, X: pd.DataFrame, y=None):

      for i in X.columns:
         Q1 = np.quantile(X[i], 0.25)
         Q3 = np.quantile(X[i], 0.75)

         IQR = Q3 - Q1

         lower_bound = Q1 - IQR * 1.5
         upper_bound = Q3 + IQR * 1.5

         self._lower_bounds.append(lower_bound)
         self._upper_bounds.append(upper_bound)

      return self

   def transform(self, X: pd.DataFrame):
      for i in range(X.shape[1] - 1):
         lower_bound = self._lower_bounds[i]
         upper_bound = self._upper_bounds[i]

         X.iloc[:, i] = np.where(
            (X.iloc[:, i] < lower_bound), lower_bound, X.iloc[:, i]
         )
         X.iloc[:, i] = np.where(
            (X.iloc[:, i] > upper_bound), upper_bound, X.iloc[:, i]
         )

      return X

   def fit_transform(self, X, y=None, **fit_params):
      return super().fit_transform(X, y, **fit_params)


def my_scoring(model, X, y):
   y_pred = model.predict(X)

   f1 = f1_score(y, y_pred)
   recall = recall_score(y, y_pred)

   return {"f1_score": f1, "recall_score": recall}


if __name__ == "__main__":
   df = pd.read_csv("./Credit Fraud Analysis/credit_card.csv")

   X = df.drop(["Time", "Class"], axis=1)
   y = df["Class"]

   X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

   forest_pipeline = Pipeline(
      (
         ("outlier", MyOutlierMixin()),  # You have to activate the class
         ("classifier", RandomForestClassifier(n_jobs=-1)),
      )
   )

   param_grid = {
      "classifier__n_estimators": [80, 100, 120, 140],
      "classifier__max_depth": [5, 10, 15],
   }
   # TODO: Create my own scoring function
   forest_tuning = GridSearchCV(
      forest_pipeline,
      param_grid,
      scoring=my_scoring,
      refit="f1_score",
      n_jobs=-1,
   )

   forest_tuning.fit(X_train, y_train)

   print("Best scores: ", forest_tuning.best_score_)
   print("Best Parameters: ", forest_tuning.best_params_)

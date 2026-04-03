import random

import numpy as np
import pandas as pd
from sklearn.metrics import (
   ConfusionMatrixDisplay,
   confusion_matrix,
   f1_score,
   precision_score,
   recall_score,
)


def choose_random_value(dataset: pd.DataFrame, percentage: int = 10):
   """Chooses random cells in the dataset. The amount averages to (percentege)% of the
   size of the dataset, split between the features.

   Args:
       dataset (pd.DataFrame): The dataset in question.
       percentage (float): percentage of the dataset that will be emptied.

   Returns:
       list[list[int]]: list of coordinates in the dataset
   """

   random_values: list[list[int]] = []

   for line in range(dataset.index.max() + 1):
      randomizer = random.randint(percentage, 100)
      column = random.randint(0, len(dataset.columns) - 2)

      if randomizer <= percentage:
         random_values.append([line, column])

   return random_values


def calculates_scores(y_true, y_pred) -> dict[str, float]:
   precision = precision_score(y_true, y_pred)
   recall = recall_score(y_true, y_pred)
   f1 = f1_score(y_true, y_pred)

   return {"precision": precision, "recall": recall, "f1": f1}  # type: ignore


def prints_scores(scores: dict[str, float], model_name: str) -> None:

   print(f"Precision Score for {model_name}: {scores['precision']:.2f}")
   print(f"Recall Score for {model_name}: {scores['recall']:.2f}")
   print(f"F1 Score for {model_name}: {scores['f1']:.2f}")


def creates_conf_matrix(y_true, y_test, *, labels=None) -> ConfusionMatrixDisplay:
   conf_matrix = confusion_matrix(y_true, y_test, labels=labels)
   conf_display = ConfusionMatrixDisplay(conf_matrix, display_labels=labels)

   return conf_display


def _my_load_iris() -> pd.DataFrame:
   # Only for testing purposes
   from sklearn.datasets import load_iris

   X, y = load_iris(return_X_y=True, as_frame=True)

   df = pd.DataFrame(X)
   df["Target"] = y

   return df


if __name__ == "__main__":
   df = _my_load_iris()

   print(choose_random_value(df))
   # df.to_csv("./machine learning practice/iris.csv", index=False)

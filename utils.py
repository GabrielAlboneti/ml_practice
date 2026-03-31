import random

import numpy as np
import pandas as pd


def _my_load_iris() -> pd.DataFrame:
    # Only for testing purposes
    from sklearn.datasets import load_iris

    X, y = load_iris(return_X_y=True, as_frame=True)

    df = pd.DataFrame(X)
    df["Target"] = y

    return df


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


if __name__ == "__main__":
    df = _my_load_iris()

    print(choose_random_value(df))
    # df.to_csv("./machine learning practice/iris.csv", index=False)

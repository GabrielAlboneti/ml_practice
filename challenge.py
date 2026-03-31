"""
The purpose of this code is to control the difficulty level of the practice.

Turn on whatever configuration you want to make the practice harder.
"""

import numpy as np
import pandas as pd
import regex
from utils import choose_random_value

# Settings
# - Missing data: ON/OFF;
# - Outliers: ON/OFF;
# - Incorrect data (?/n): ON/OFF;
# - ;


class DifficultyManager:
    def __init__(self, dataset: str) -> None:
        self.dataset = dataset

        self._missing = False
        self._outliers = False
        self._incorrect = False

    @property
    def missing(self):
        return self._missing

    @property
    def outliers(self):
        return self._outliers

    @property
    def incorrect(self):
        return self._incorrect

    def _read_dataset(self) -> pd.DataFrame:
        is_json = regex.match(r".+\.json", self.dataset)

        if is_json:
            return pd.read_json(self.dataset, lines=True)

        return pd.read_csv(self.dataset)

    def _save_dataset(self, dataset: pd.DataFrame):
        is_json = regex.match(r".+\.json", self.dataset)

        if is_json:
            new_dataset = regex.sub(r"\.json", ".csv", self.dataset)
            return dataset.to_csv(new_dataset)

        return dataset.to_csv(self.dataset)

    def _add_missing_values(self):
        dataset = self._read_dataset()
        random_values = choose_random_value(dataset)

        for coordinate in random_values:
            line, column = coordinate

            if isinstance(dataset.iloc[line, column], str):
                dataset.iloc[line, column] = ""
                continue

            dataset.iloc[line, column] = np.nan
        return dataset

    def settings(self, missing_data: bool):
        if missing_data:
            missing_df = self._add_missing_values()
            self._save_dataset(missing_df)


if __name__ == "__main__":
    DATASET_PATH = "./machine learning practice/diamonds.json"

    difficulty = DifficultyManager(DATASET_PATH)

    difficulty.settings(missing_data=True)

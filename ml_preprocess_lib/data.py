"""Data loading utilities for tabular machine learning datasets."""

from pathlib import Path

import pandas as pd


class DataLoader:# This class is used to load data from a CSV file and
# return it as a pandas DataFrame.
    """Load tabular datasets from disk.

    Args:
        path: Path to the CSV file that should be loaded.
    """


    def __init__(self, path: str | Path) -> None:# This function stores the path of the CSV file that
# will be loaded later.

        self.path = Path(path)

    def validate_exists(self) -> None:# This function checks whether the CSV file exists.
# An error is raised if the file cannot be found.
        """Raise an error when the configured CSV path does not exist."""
 
        if not self.path.exists():
            raise FileNotFoundError(f"CSV file does not exist: {self.path}")

    def load_csv(self, **read_csv_kwargs: object) -> pd.DataFrame:# This function loads the CSV file into a DataFrame
# after verifying that the file exists.
        """Load the configured CSV file as a pandas DataFrame.

        Args:
            **read_csv_kwargs: Optional keyword arguments forwarded to
                ``pandas.read_csv``.

        Returns:
            A DataFrame containing the CSV data.
        """

        self.validate_exists()
        return pd.read_csv(self.path, **read_csv_kwargs)

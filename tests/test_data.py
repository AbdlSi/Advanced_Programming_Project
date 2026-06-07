"""Tests for CSV data loading."""

import pandas as pd
import pytest

from ml_preprocess_lib import DataLoader


def test_load_csv_reads_dataframe() -> None:
    """DataLoader should read an existing CSV into a DataFrame."""
    dataframe = DataLoader("tests/sample_data.csv").load_csv()

    assert isinstance(dataframe, pd.DataFrame)
    assert list(dataframe.columns) == ["age", "income", "city", "purchased"]
    assert len(dataframe) == 4


def test_load_csv_missing_file_raises_error() -> None:
    """DataLoader should reject missing files with FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        DataLoader("tests/missing.csv").load_csv()

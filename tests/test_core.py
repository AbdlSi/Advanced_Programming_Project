"""Tests for preprocessing strategies and pipeline behavior."""

import numpy as np
import pandas as pd

from ml_preprocess_lib import (
    LabelEncoder,
    MeanImputer,
    MedianImputer,
    MinMaxScaler,
    ModeImputer,
    PreprocessingPipeline,
    StandardScaler,
    StepFactory,
)


def test_mean_imputation() -> None:
    """MeanImputer should fill missing numeric values with the mean."""
    dataframe = pd.DataFrame({"age": [10.0, 20.0, np.nan]})

    result = MeanImputer(columns=["age"]).transform(dataframe)

    assert result["age"].tolist() == [10.0, 20.0, 15.0]


def test_median_imputation() -> None:
    """MedianImputer should fill missing numeric values with the median."""
    dataframe = pd.DataFrame({"score": [1.0, 100.0, 3.0, np.nan]})

    result = MedianImputer(columns=["score"]).transform(dataframe)

    assert result["score"].tolist() == [1.0, 100.0, 3.0, 3.0]


def test_mode_imputation() -> None:
    """ModeImputer should fill missing values with the most frequent value."""
    dataframe = pd.DataFrame({"city": ["A", "B", "A", None]})

    result = ModeImputer(columns=["city"]).transform(dataframe)

    assert result["city"].tolist() == ["A", "B", "A", "A"]


def test_standard_scaling() -> None:
    """StandardScaler should create zero mean and unit population std columns."""
    dataframe = pd.DataFrame({"value": [1.0, 2.0, 3.0]})

    result = StandardScaler(columns=["value"]).transform(dataframe)

    assert np.isclose(result["value"].mean(), 0.0)
    assert np.isclose(result["value"].std(ddof=0), 1.0)


def test_minmax_scaling() -> None:
    """MinMaxScaler should scale values into the zero-to-one range."""
    dataframe = pd.DataFrame({"value": [10.0, 20.0, 30.0]})

    result = MinMaxScaler(columns=["value"]).transform(dataframe)

    assert result["value"].tolist() == [0.0, 0.5, 1.0]


def test_full_pipeline_execution() -> None:
    """Pipeline should execute nested steps in order and return clean data."""
    dataframe = pd.DataFrame(
        {
            "age": [20.0, np.nan, 40.0],
            "income": [100.0, 200.0, np.nan],
            "city": ["A", "B", None],
        }
    )
    pipeline = PreprocessingPipeline()
    pipeline.add_steps(
        [
            [MeanImputer(columns=["age", "income"]), ModeImputer(columns=["city"])],
            StandardScaler(columns=["age", "income"]),
            LabelEncoder(columns=["city"]),
        ]
    )

    result = pipeline.run(dataframe)

    assert result.isna().sum().sum() == 0
    assert list(result.columns) == ["age", "income", "city"]
    assert np.isclose(result["age"].mean(), 0.0)
    assert result["city"].tolist() == [0, 1, 0]


def test_step_factory_creates_steps_by_name() -> None:
    """StepFactory should create registered preprocessing strategies."""
    step = StepFactory.create("minmax_scaler", columns=["value"])

    assert isinstance(step, MinMaxScaler)

"""Core preprocessing strategies and pipeline implementation."""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd

from ml_preprocess_lib.utils import process_columns_parallel, recursive_flatten_steps


class PreprocessingStep(ABC):  # An abstract base class for all preprocessing steps
# It provides a common structure that other preprocessing classes
# can follow when modifying a DataFrame.
    """Abstract interface for all DataFrame preprocessing steps.

    Args:
        columns: Optional list of columns that the step should transform.
    """

    def __init__(self, columns: list[str] | None = None) -> None:

        self.columns = columns

    @abstractmethod
    def transform(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Transform a DataFrame and return the transformed copy.

        Args:
            dataframe: Input DataFrame.

        Returns:
            A transformed DataFrame.
        """

        pass

    def _copy(self, dataframe: pd.DataFrame) -> pd.DataFrame:

        return dataframe.copy()


class Imputer(PreprocessingStep):# This class is used as a parent class for preprocessing steps that
# deal with missing values in a DataFrame.
    """Base class for missing-value imputation strategies."""
  

    def _target_columns(self, dataframe: pd.DataFrame) -> list[str]:# This function determines which columns should be processed.

        return self.columns or list(dataframe.columns)


class MeanImputer(Imputer):# This class fills missing values in numeric columns using the
# mean (average) value of each column.
    """Fill missing numeric values with each column's mean."""


    def transform(self, dataframe: pd.DataFrame) -> pd.DataFrame:# This function creates a copy of the DataFrame and replaces
# missing values in numeric columns with the column mean.

        result = self._copy(dataframe)
        columns = [
            column
            for column in self._target_columns(result)
            if pd.api.types.is_numeric_dtype(result[column])
        ]

        def fill_column(column: str) -> tuple[str, pd.Series]:# This helper function fills the missing values of a single
# column using that column's mean value.
            return column, result[column].fillna(result[column].mean())

        for column, values in process_columns_parallel(columns, fill_column).items():
            result[column] = values
        return result


class MedianImputer(Imputer):# This class fills missing values in numeric columns using the
# median value of each column.
    """Fill missing numeric values with each column's median."""


    def transform(self, dataframe: pd.DataFrame) -> pd.DataFrame:# This function creates a copy of the DataFrame and replaces
# missing values in numeric columns with the column median.

        result = self._copy(dataframe)
        columns = [
            column
            for column in self._target_columns(result)
            if pd.api.types.is_numeric_dtype(result[column])
        ]

        def fill_column(column: str) -> tuple[str, pd.Series]:# This helper function fills the missing values of a single
# column using that column's median value.
            return column, result[column].fillna(result[column].median())

        for column, values in process_columns_parallel(columns, fill_column).items():
            result[column] = values
        return result


class ModeImputer(Imputer):# This class is used to fill missing values using the most
# common value (mode) in each column.
    """Fill missing values with each column's most common value."""


    def transform(self, dataframe: pd.DataFrame) -> pd.DataFrame:# This function creates a copy of the DataFrame and replaces
# missing values with the most common value in each column.

        result = self._copy(dataframe)
        columns = self._target_columns(result)

        def fill_column(column: str) -> tuple[str, pd.Series]:# This function fills the missing values in a column using
# the most frequently occurring value in that column.
            modes = result[column].mode(dropna=True)
            fill_value = modes.iloc[0] if not modes.empty else None
            return column, result[column].fillna(fill_value)

        for column, values in process_columns_parallel(columns, fill_column).items():
            result[column] = values
        return result


class Scaler(PreprocessingStep):# This class is used as a base class for scaling methods.
# It provides helper functionality for selecting numeric
# columns that can be scaled.
    """Base class for numeric scaling strategies."""

    def _target_columns(self, dataframe: pd.DataFrame) -> list[str]:# This function determines which numeric columns should be
# scaled. If no columns are specified, all numeric columns
# in the DataFrame are selected
        candidates = self.columns or list(dataframe.columns)
        return [
            column
            for column in candidates
            if pd.api.types.is_numeric_dtype(dataframe[column])
        ]


class StandardScaler(Scaler):# This class is used to standardize numeric columns so that
# they have a mean of 0 and a standard deviation of 1.
    """Standardize numeric columns to zero mean and unit variance."""

    def transform(self, dataframe: pd.DataFrame) -> pd.DataFrame:# This function creates a copy of the DataFrame and applies
# standard scaling to the selected numeric columns.

        result = self._copy(dataframe)
        columns = self._target_columns(result)

        def scale_column(column: str) -> tuple[str, pd.Series]:# This function standardizes a single column by subtracting
# its mean and dividing by its standard deviation.
            values = result[column].astype(float)
            std = values.std(ddof=0)
            if np.isclose(std, 0.0):
                return column, pd.Series(np.zeros(len(values)), index=values.index)
            return column, (values - values.mean()) / std

        for column, values in process_columns_parallel(columns, scale_column).items():
            result[column] = values
        return result


class MinMaxScaler(Scaler):# This class scales numeric columns to a range between 0 and 1
# based on the minimum and maximum values in each column.
    """Scale numeric columns into the zero-to-one range."""

    def transform(self, dataframe: pd.DataFrame) -> pd.DataFrame:# This function creates a copy of the DataFrame and applies
# Min-Max scaling to the selected numeric columns.

        result = self._copy(dataframe)
        columns = self._target_columns(result)

        def scale_column(column: str) -> tuple[str, pd.Series]:# This function scales a single column by converting its values
# to a range between 0 and 1 using the Min-Max scaling formula.
            values = result[column].astype(float)
            minimum = values.min()
            maximum = values.max()
            range_value = maximum - minimum
            if np.isclose(range_value, 0.0):
                return column, pd.Series(np.zeros(len(values)), index=values.index)
            return column, (values - minimum) / range_value

        for column, values in process_columns_parallel(columns, scale_column).items():
            result[column] = values
        return result


class LabelEncoder(PreprocessingStep):# This class converts categorical values into numeric labels
# so they can be used more easily in machine learning models.
    """Encode categorical columns as integer category codes."""

    def transform(self, dataframe: pd.DataFrame) -> pd.DataFrame:# This function creates a copy of the DataFrame and encodes
# the selected categorical columns into numeric values.

        result = self._copy(dataframe)
        columns = self.columns or [
            column
            for column in result.columns
            if not pd.api.types.is_numeric_dtype(result[column])
        ]

        def encode_column(column: str) -> tuple[str, pd.Series]:# This function converts the unique categories in a column
# into integer codes.
            values = result[column].astype("category")
            return column, pd.Series(values.cat.codes, index=result.index)

        for column, values in process_columns_parallel(columns, encode_column).items():
            result[column] = values
        return result


class OneHotEncoder(PreprocessingStep):# This class converts categorical values into separate binary
# columns so that each category has its own column.
    """Encode categorical columns as one-hot indicator columns."""

    def transform(self, dataframe: pd.DataFrame) -> pd.DataFrame:# This function creates a copy of the DataFrame and applies
# one-hot encoding to the selected categorical columns.

        result = self._copy(dataframe)
        columns = self.columns or [
            column
            for column in result.columns
            if not pd.api.types.is_numeric_dtype(result[column])
        ]
        return pd.get_dummies(result, columns=columns, dtype=int)


class StepFactory:# This class is used to create preprocessing step objects
# based on a name provided by the user.
    """Create and register preprocessing steps by string name."""

    _registry: dict[str, type[PreprocessingStep]] = {
        "mean_imputer": MeanImputer,
        "median_imputer": MedianImputer,
        "mode_imputer": ModeImputer,
        "standard_scaler": StandardScaler,
        "minmax_scaler": MinMaxScaler,
        "label_encoder": LabelEncoder,
        "onehot_encoder": OneHotEncoder,
    }# This dictionary stores the available preprocessing step
# classes and their corresponding names.

    @classmethod
    def create(cls, name: str, **kwargs: Any) -> PreprocessingStep:# This function creates and returns a preprocessing step
# object based on the provided step name.
        """Create a preprocessing step from the factory registry.

        Args:
            name: Registered strategy name.
            **kwargs: Arguments passed to the selected step class.

        Returns:
            A configured preprocessing step.
        """

        try:
            step_class = cls._registry[name]
        except KeyError as exc:
            available = ", ".join(sorted(cls._registry))
            raise ValueError(f"Unknown preprocessing step '{name}'. Available: {available}") from exc
        return step_class(**kwargs)

    @classmethod
    def register(cls, name: str, step_class: type[PreprocessingStep]) -> None:# This function adds a new preprocessing step class to
# the registry so it can be created later using its name.
        """Register a new preprocessing step class.

        Args:
            name: Name used later by ``create``.
            step_class: Concrete subclass of ``PreprocessingStep``.
        """

        if not issubclass(step_class, PreprocessingStep):
            raise TypeError("step_class must inherit from PreprocessingStep.")
        cls._registry[name] = step_class


class PreprocessingPipeline:# This class is used to organize multiple preprocessing steps
# and apply them to a DataFrame in a specific order.
    """Run a sequence of preprocessing steps on a DataFrame.

    Args:
        steps: Optional initial list of preprocessing steps.
    """

    def __init__(self, steps: list[PreprocessingStep] | None = None) -> None:# This function initializes the pipeline and optionally
# adds preprocessing steps when the pipeline is created.

        self._steps: list[PreprocessingStep] = []
        if steps:
            self.add_steps(steps)

    @property
    def steps(self) -> tuple[PreprocessingStep, ...]:# This property returns all preprocessing steps that have
# been added to the pipeline.
        """Return the configured preprocessing steps as an immutable tuple."""
        return tuple(self._steps)

    def add_step(self, step: PreprocessingStep) -> None:# This function adds a single preprocessing step to the pipeline.
# The step must be an instance of PreprocessingStep.
        """Add one preprocessing step to the pipeline.

        Args:
            step: A concrete preprocessing step.
        """

        if not isinstance(step, PreprocessingStep):
            raise TypeError("step must be an instance of PreprocessingStep.")
        self._steps.append(step)

    def add_steps(self, steps: list[object]) -> None:# This function adds multiple preprocessing steps to the pipeline.
# Nested collections of steps are flattened before being added.
        """Add multiple preprocessing steps, including nested step lists.

        Args:
            steps: Step objects or nested iterables of step objects.
        """
  
        for step in recursive_flatten_steps(steps):
            self.add_step(step)

    def run(self, dataframe: pd.DataFrame) -> pd.DataFrame:# This function applies all preprocessing steps in the pipeline
# to the DataFrame one after another and returns the final result.
        """Execute all configured steps in order.

        Args:
            dataframe: Input DataFrame.

        Returns:
            The fully transformed DataFrame.
        """
 
        result = dataframe.copy()
        for step in self._steps:
            result = step.transform(result)
        return result

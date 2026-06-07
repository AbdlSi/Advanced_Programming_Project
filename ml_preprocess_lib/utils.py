"""Utility helpers for functional, concurrent, and recursive workflows."""
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

import pandas as pd

T = TypeVar("T")
U = TypeVar("U")


def compose_functions(
    *functions: Callable[[pd.DataFrame], pd.DataFrame],
) -> Callable[[pd.DataFrame], pd.DataFrame]:  # This function uses higher-order functions concept.
    #Its main purpose it applying the argument functions to the argument DataFrame then return the modified DataFrame.
    #Note: Callable[] is a typehint for the agrument "*functions" to specify that the input and output should be a Dataframe.
    """Compose DataFrame transformation functions into one function.

    Args:
        *functions: Transformation functions that accept and return a DataFrame.

    Returns:
        A function that applies the given transformations in order.
    """

    def composed(dataframe: pd.DataFrame) -> pd.DataFrame: #Here the argument functions are applied to the DataFrame.
        result = dataframe
        for function in functions:
            result = function(result)
        return result

    return composed


def apply_pipeline(
    dataframe: pd.DataFrame,
    functions: Sequence[Callable[[pd.DataFrame], pd.DataFrame]],
) -> pd.DataFrame: # This function mainly used to make using the compose_functions() more conveniet. 
    #So instead of using the function as compose_functions(*functions)(df) you can just write it like compose_functions(df, functions) 
    """Apply a sequence of transformation functions to a DataFrame.

    Args:
        dataframe: Input DataFrame to transform.
        functions: Ordered transformation functions.

    Returns:
        The transformed DataFrame.
    """

    return compose_functions(*functions)(dataframe)


def process_columns_parallel(
    columns: Iterable[str],
    worker: Callable[[str], tuple[str, pd.Series]],
    max_workers: int | None = None,
) -> dict[str, pd.Series]:# This function is mainly used to make processing multiple columns in parallel
# more convenient. Instead of manually creating a ThreadPoolExecutor and
# collecting the results, you can simply provide the columns and a worker function.
    """Process DataFrame columns concurrently with a worker function.

    Args:
        columns: Column names to process.
        worker: Function that receives a column name and returns the new values.
        max_workers: Optional maximum number of worker threads.

    Returns:
        A dictionary mapping column names to processed Series values.
    """
 
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return dict(executor.map(worker, columns))


def recursive_flatten_steps(steps: Iterable[object]) -> list[object]:# This function is mainly used to flatten nested collections of preprocessing
# steps into a single list, making pipeline execution and step management
# simpler and more convenient.
    """Recursively flatten nested preprocessing step collections.

    Args:
        steps: A possibly nested iterable of preprocessing step objects.

    Returns:
        A flat list of step objects.
    """

    flattened: list[object] = []
    for step in steps:
        if isinstance(step, str):
            raise TypeError("Pipeline steps must be objects, not strings.")
        if isinstance(step, Iterable):
            flattened.extend(recursive_flatten_steps(step))
        else:
            flattened.append(step)
    return flattened

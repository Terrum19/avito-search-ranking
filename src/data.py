"""Загрузка подготовленных Parquet-таблиц train и test."""
from typing import Iterable, Optional
import pandas as pd

from .config import TRAIN_PARQUET, TEST_PARQUET


def load_train(columns: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Загружает train.parquet, отсортированный по (search_id, item_id)."""
    cols = list(columns) if columns is not None else None
    return pd.read_parquet(TRAIN_PARQUET, columns=cols)


def load_test(columns: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Загружает test.parquet, отсортированный по (search_id, item_id)."""
    cols = list(columns) if columns is not None else None
    return pd.read_parquet(TEST_PARQUET, columns=cols)


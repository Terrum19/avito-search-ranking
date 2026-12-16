"""Конвертация train.csv.gz и test.csv.gz в отсортированные Parquet-файлы и базовая верификация."""
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd

from .config import (
    DATA_DIR,
    EXPECTED_TEST_FINGERPRINT,
    PACK_SCRIPT,
    SAMPLE_SUB_CSV,
    TEST_CSV,
    TEST_PARQUET,
    TRAIN_CSV,
    TRAIN_PARQUET,
)
from .metrics import evaluate_oof


def _read_and_sort(csv_path: Path, is_train: bool) -> pd.DataFrame:
    """Читает CSV.GZ со строгими строковыми ID и сортирует по (search_id, item_id)."""
    # Читаем сначала с keep_default_na=True для текстов, но search_id/item_id всегда строки без NaN
    na_vals = ["", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan",
               "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null"]
    dtype_map = {
        "search_id": "string",
        "item_id": "string",
        "day": "int8",
        "pctr": "float32",
        "price": "float64",
        "item_age_days": "float32",
        "category": "int32",
        "location_id": "int32",
        "query": "string",
        "title": "string",
        "user_known": "float32",
        "user_history_present": "float32",
        "user_views_7d": "float32",
        "user_item_views_7d": "float32",
        "user_logcat_views_7d": "float32",
        "user_item_hours_since_view": "float32",
        "user_logcat_view_share_7d": "float32",
        "user_logcat_hours_since_view": "float32",
        "user_logcat_median_view_price_7d": "float64",
        "price_vs_user_logcat_median_7d": "float32",
    }
    if is_train:
        dtype_map["target"] = "int8"

    df = pd.read_csv(
        csv_path,
        compression="gzip",
        dtype=dtype_map,
        keep_default_na=True,
        na_values={"query": na_vals, "title": na_vals},
    )
    # Гарантируем, что ID не содержат NaN
    assert not df["search_id"].isna().any() and not df["item_id"].isna().any(), "Обнаружены NaN в ID!"
    df["search_id"] = df["search_id"].astype(str)
    df["item_id"] = df["item_id"].astype(str)
    df["query"] = df["query"].fillna("").astype(str)
    df["title"] = df["title"].fillna("").astype(str)

    df = df.sort_values(["search_id", "item_id"], ascending=[True, True], kind="mergesort").reset_index(drop=True)
    return df


def main():
    print("Конвертация train.csv.gz -> train.parquet...")
    train = _read_and_sort(TRAIN_CSV, is_train=True)
    assert len(train) == 3_241_272, f"Неожиданное число строк train: {len(train)}"
    assert train["search_id"].nunique() == 95_040
    train.to_parquet(TRAIN_PARQUET, index=False)
    print(f"Сохранено {TRAIN_PARQUET}: {train.shape}")

    print("Конвертация test.csv.gz -> test.parquet...")
    test = _read_and_sort(TEST_CSV, is_train=False)
    assert len(test) == 979_632, f"Неожиданное число строк test: {len(test)}"
    assert test["search_id"].nunique() == 29_368
    test.to_parquet(TEST_PARQUET, index=False)
    print(f"Сохранено {TEST_PARQUET}: {test.shape}")

    print("Верификация метрики pctr на дне 4...")
    day4 = train.loc[train["day"] == 4, ["search_id", "item_id", "day", "target", "pctr"]]
    res_d4 = evaluate_oof(day4, "pctr")
    print(f"День 4: активных выдач={res_d4['n_active']}, NDCG@10(pctr)={res_d4['ndcg10']:.10f}")
    assert res_d4["n_active"] == 6397, f"Ожидалось 6397 активных выдач, получено {res_d4['n_active']}"
    assert abs(res_d4["ndcg10"] - 0.2635636165) < 1e-8, f"Несовпадение метрики: {res_d4['ndcg10']}"

    print("Верификация pack_submission.py на sample_submission.csv...")
    tmp_out = DATA_DIR / "_verify_sample_top10.txt"
    if tmp_out.exists():
        tmp_out.unlink()
    subprocess.run(
        [
            sys.executable,
            str(PACK_SCRIPT),
            str(SAMPLE_SUB_CSV),
            "--candidates",
            str(TEST_CSV),
            "--output",
            str(tmp_out),
        ],
        check=True,
    )
    fp = tmp_out.read_text(encoding="ascii").splitlines()[1]
    tmp_out.unlink()
    assert fp == EXPECTED_TEST_FINGERPRINT, f"Несовпадение отпечатка: {fp}"
    print(f"Отпечаток теста подтверждён: {fp}")


if __name__ == "__main__":
    main()

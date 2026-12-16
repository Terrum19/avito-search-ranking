"""Генерация, проверка и упаковка сабмита для Stepik."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import PACK_SCRIPT, SAMPLE_SUB_CSV, SUB_DIR, TEST_CSV, EXPECTED_TEST_FINGERPRINT


def make_submission(test_df: pd.DataFrame, scores: np.ndarray, name: str) -> Path:
    """Сохраняет CSV (search_id,item_id,score), проверяет целостность и упаковывает через pack_submission.py."""
    scores = np.asarray(scores, dtype=np.float64)
    if len(scores) != len(test_df):
        raise ValueError(f"Ожидалось {len(test_df)} скоров, получено {len(scores)}")
    if not np.isfinite(scores).all():
        raise ValueError("Обнаружены NaN или Inf в прогнозах")

    sub = pd.DataFrame({
        "search_id": test_df["search_id"].astype(str),
        "item_id": test_df["item_id"].astype(str),
        "score": scores,
    })

    # Выравниваем порядок строк строго по sample_submission.csv
    sample_keys = pd.read_csv(
        SAMPLE_SUB_CSV,
        usecols=["search_id", "item_id"],
        dtype={"search_id": "string", "item_id": "string"},
        keep_default_na=False,
    )
    sub = sample_keys.merge(sub, on=["search_id", "item_id"], how="left", sort=False, validate="one_to_one")
    if sub["score"].isna().any():
        raise ValueError("Не все пары из sample_submission.csv присутствуют в test_df")

    csv_path = SUB_DIR / f"{name}.csv"
    txt_path = SUB_DIR / f"{name}-top10.txt"
    if txt_path.exists():
        txt_path.unlink()

    sub.to_csv(csv_path, index=False)

    cmd = [
        sys.executable,
        str(PACK_SCRIPT),
        str(csv_path),
        "--candidates",
        str(TEST_CSV),
        "--output",
        str(txt_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print(res.stdout.strip())

    # Проверяем заголовок и SHA-256 отпечаток
    lines = txt_path.read_text(encoding="ascii").splitlines()
    assert lines[0] == "BOOTCAMP-TOP10-1", f"Неверный заголовок: {lines[0]}"
    assert lines[1] == EXPECTED_TEST_FINGERPRINT, f"Неверный отпечаток: {lines[1]}"

    # Диагностика корреляции и пересечения топ-10 с pctr
    check_df = test_df[["search_id", "item_id", "pctr"]].copy()
    check_df["score"] = scores
    corr, _ = spearmanr(check_df["pctr"], check_df["score"])

    top10_pctr = (
        check_df.sort_values(["search_id", "pctr", "item_id"], ascending=[True, False, True])
        .groupby("search_id", sort=False)
        .head(10)
    )
    top10_pred = (
        check_df.sort_values(["search_id", "score", "item_id"], ascending=[True, False, True])
        .groupby("search_id", sort=False)
        .head(10)
    )
    p_sets = top10_pctr.groupby("search_id")["item_id"].apply(set)
    s_sets = top10_pred.groupby("search_id")["item_id"].apply(set)
    overlap = float(np.mean([len(p_sets[sid] & s_sets[sid]) / min(10, len(p_sets[sid])) for sid in p_sets.index]))

    q = np.quantile(scores, [0.0, 0.05, 0.5, 0.95, 1.0])
    print(
        f"Сабмит {name}: строк={len(sub):,}, "
        f"score quantiles [0,5%,50%,95%,100%]={np.round(q, 5).tolist()}, "
        f"Spearman(pctr, score)={corr:.4f}, "
        f"Top10 overlap с pctr={overlap:.4f}"
    )
    return txt_path


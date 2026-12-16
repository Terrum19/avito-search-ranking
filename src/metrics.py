"""Точный расчёт метрики NDCG@10 и парное сравнение моделей."""
from typing import Dict, Any
import numpy as np
import pandas as pd


def dcg10_per_search(df: pd.DataFrame, score_col: str) -> pd.Series:
    """Считает DCG@10 внутри каждого search_id с линейным gain (target = 0, 1, 3).

    При равном score выше ставится объявление с лексикографически меньшим item_id.
    """
    cols = ["search_id", "item_id", "target"]
    if score_col != "target":
        cols.append(score_col)
    sub = df[cols].copy()
    sub = sub.sort_values(
        ["search_id", score_col, "item_id"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    pos = sub.groupby("search_id", sort=False).cumcount().to_numpy() + 1
    mask = pos <= 10
    gain = np.zeros(len(sub), dtype=np.float64)
    gain[mask] = sub["target"].to_numpy(dtype=np.float64)[mask] / np.log2(pos[mask] + 1.0)
    return pd.Series(gain, index=sub.index).groupby(sub["search_id"], sort=False).sum()


def ndcg10_per_search(
    df: pd.DataFrame,
    score_col: str,
    ideal: pd.Series | None = None,
) -> pd.Series:
    """Возвращает Series NDCG@10 для всех активных выдач (ideal > 0)."""
    if ideal is None:
        ideal = dcg10_per_search(df, "target")
        ideal = ideal[ideal > 0]
    actual = dcg10_per_search(df, score_col).reindex(ideal.index).fillna(0.0)
    ndcg = actual / ideal
    return ndcg


def evaluate_oof(df: pd.DataFrame, score_col: str) -> Dict[str, Any]:
    """Полная оценка предсказаний: общий NDCG@10, по дням и по типу действия (клик vs контакт)."""
    ideal = dcg10_per_search(df, "target")
    ideal = ideal[ideal > 0]
    ndcg = ndcg10_per_search(df, score_col, ideal=ideal)

    search_meta = (
        df.groupby("search_id", sort=False)
        .agg(day=("day", "first"), max_target=("target", "max"))
        .reindex(ndcg.index)
    )
    by_day = {
        int(day): float(ndcg.loc[search_meta["day"] == day].mean())
        for day in sorted(search_meta["day"].unique())
    }
    has_contact_mask = search_meta["max_target"] == 3
    click_only_mask = search_meta["max_target"] == 1
    return {
        "n_active": int(len(ndcg)),
        "ndcg10": float(ndcg.mean()),
        "by_day": by_day,
        "click_only_ndcg10": float(ndcg.loc[click_only_mask].mean()),
        "contact_ndcg10": float(ndcg.loc[has_contact_mask].mean()),
        "n_click_only": int(click_only_mask.sum()),
        "n_contact": int(has_contact_mask.sum()),
        "per_search": ndcg,
    }


def paired_comparison(
    df: pd.DataFrame,
    base_col: str,
    new_col: str,
) -> Dict[str, Any]:
    """Парное сравнение двух моделей на одинаковых активных выдачах с 95% ДИ."""
    ideal = dcg10_per_search(df, "target")
    ideal = ideal[ideal > 0]
    base_ndcg = ndcg10_per_search(df, base_col, ideal=ideal)
    new_ndcg = ndcg10_per_search(df, new_col, ideal=ideal)

    diff = new_ndcg - base_ndcg
    n = len(diff)
    mean_base = float(base_ndcg.mean())
    mean_new = float(new_ndcg.mean())
    delta = float(diff.mean())
    se = float(diff.std(ddof=1) / np.sqrt(n))
    ci_low = delta - 1.96 * se
    ci_high = delta + 1.96 * se

    search_max_t = df.groupby("search_id", sort=False)["target"].max().reindex(diff.index)
    click_mask = search_max_t == 1
    contact_mask = search_max_t == 3

    return {
        "n_active": int(n),
        "mean_base": mean_base,
        "mean_new": mean_new,
        "delta": delta,
        "delta_pct": 100.0 * delta / mean_base if mean_base > 0 else 0.0,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "n_better": int((diff > 1e-12).sum()),
        "n_same": int((diff.abs() <= 1e-12).sum()),
        "n_worse": int((diff < -1e-12).sum()),
        "delta_click_only": float(diff.loc[click_mask].mean()),
        "delta_contact": float(diff.loc[contact_mask].mean()),
    }

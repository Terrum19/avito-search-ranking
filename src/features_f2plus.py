"""Признаки Group F2+: хронологическая траектория pctr для item_id внутри дня и между соседними выдачами."""
from __future__ import annotations

import gc
import time
import numpy as np
import pandas as pd
import polars as pl

from .config import CACHE_DIR
from .data import load_test, load_train


def build_group_f2plus(
    df_meta: pd.DataFrame,
    gb_df: pd.DataFrame,
    split_name: str,
    force: bool = False,
) -> pd.DataFrame:
    """Строит хронологические признаки динамики pctr по item_id внутри дня (zero leakage, без таргета)."""
    cache_path = CACHE_DIR / f"group_f2plus_{split_name}.parquet"
    if cache_path.exists() and not force:
        return pd.read_parquet(cache_path)

    eps = 1e-6
    n_rows = len(df_meta)
    pl_d = pl.DataFrame({
        "__row_id": np.arange(n_rows, dtype=np.int32),
        "search_id": df_meta["search_id"].to_numpy(),
        "item_id": df_meta["item_id"].to_numpy(),
        "day": df_meta["day"].to_numpy(),
        "pctr": df_meta["pctr"].to_numpy().astype(np.float64),
        "item_age_days": df_meta["item_age_days"].to_numpy().astype(np.float64),
        "price": df_meta["price"].to_numpy().astype(np.float64),
        "query": df_meta["query"].to_numpy(),
        "pctr_ws_pct_rank": gb_df["pctr_ws_pct_rank"].to_numpy().astype(np.float64),
        "search_size": gb_df["search_size"].to_numpy().astype(np.float64),
    }).with_columns([
        (
            pl.col("pctr").clip(eps, 1.0 - eps) / (1.0 - pl.col("pctr").clip(eps, 1.0 - eps))
        ).log().alias("logit_pctr"),
    ])

    # Сортируем хронологически: по объявлению, дню, возрасту (прокси времени показа), search_id
    d = pl_d.sort(["item_id", "day", "item_age_days", "search_id"])
    del pl_d
    gc.collect()

    w_day_item = ["day", "item_id"]
    w_day_item_q = ["day", "item_id", "query"]

    d = d.with_columns([
        pl.len().over(w_day_item).alias("n_day"),
        pl.int_range(0, pl.len()).over(w_day_item).alias("idx_day"),
        pl.col("pctr").shift(-1).over(w_day_item).alias("next1_pctr"),
        pl.col("pctr").shift(-2).over(w_day_item).alias("next2_pctr"),
        pl.col("pctr").shift(1).over(w_day_item).alias("prev1_pctr"),
        pl.col("logit_pctr").shift(-1).over(w_day_item).alias("next1_logit"),
        pl.col("logit_pctr").shift(1).over(w_day_item).alias("prev1_logit"),
        pl.col("item_age_days").shift(-1).over(w_day_item).alias("next1_age"),
        pl.col("item_age_days").shift(1).over(w_day_item).alias("prev1_age"),
        pl.col("price").shift(-1).over(w_day_item).alias("next1_price"),
        pl.col("query").shift(-1).over(w_day_item).alias("next1_query"),
        pl.col("query").shift(1).over(w_day_item).alias("prev1_query"),
        pl.col("search_id").shift(-1).over(w_day_item).alias("next1_sid"),
        pl.col("search_id").shift(1).over(w_day_item).alias("prev1_sid"),
        pl.col("pctr_ws_pct_rank").shift(-1).over(w_day_item).alias("next1_pctr_rank"),
        pl.col("pctr").reverse().cum_max().reverse().shift(-1).over(w_day_item).alias("fut_max_pctr"),
        pl.col("pctr").reverse().cum_min().reverse().shift(-1).over(w_day_item).alias("fut_min_pctr"),
        pl.col("pctr").reverse().cum_sum().reverse().shift(-1).over(w_day_item).alias("fut_sum_pctr"),
        pl.col("pctr").cum_min().shift(1).over(w_day_item).alias("past_min_pctr"),
        pl.col("pctr").cum_max().shift(1).over(w_day_item).alias("past_max_pctr"),
        pl.col("pctr").cum_sum().shift(1).over(w_day_item).alias("past_sum_pctr"),
        (pl.col("pctr").max().over(w_day_item) - pl.col("pctr")).alias("d_day_max_pctr"),
        (pl.col("pctr") - pl.col("pctr").min().over(w_day_item)).alias("d_day_min_pctr"),
        pl.col("pctr").std(ddof=0).over(w_day_item).fill_null(0.0).alias("day_pctr_std"),
        # Same-query траектория внутри дня
        (pl.col("pctr").shift(-1).over(w_day_item_q) - pl.col("pctr")).alias("d_next1_sameq_pctr"),
        (pl.col("logit_pctr").shift(-1).over(w_day_item_q) - pl.col("logit_pctr")).alias("d_next1_sameq_logit"),
        (pl.col("pctr") - pl.col("pctr").shift(1).over(w_day_item_q)).alias("d_prev1_sameq_pctr"),
        (pl.col("pctr").reverse().cum_max().reverse().shift(-1).over(w_day_item_q) - pl.col("pctr")).alias("d_fut_max_sameq_pctr"),
        (pl.col("pctr").max().over(w_day_item_q) - pl.col("pctr")).alias("d_day_q_max_pctr"),
        (pl.col("pctr").mean().over(w_day_item_q) - pl.col("pctr")).alias("d_day_q_mean_pctr"),
    ])

    d = d.with_columns([
        (pl.col("idx_day") < pl.col("n_day") - 1).cast(pl.Float32).alias("has_next_day"),
        (pl.col("idx_day") > 0).cast(pl.Float32).alias("has_prev_day"),
        (pl.col("n_day") == 1).cast(pl.Float32).alias("is_single_day"),
        pl.when(pl.col("n_day") > 1)
        .then(pl.col("idx_day") / (pl.col("n_day") - 1).clip(lower_bound=1))
        .otherwise(0.0)
        .alias("chrono_frac_day"),
        (pl.col("n_day") - 1 - pl.col("idx_day")).alias("n_fut"),
    ]).with_columns([
        pl.when(pl.col("n_fut") > 0)
        .then(pl.col("fut_sum_pctr") / pl.col("n_fut").clip(lower_bound=1))
        .otherwise(None)
        .alias("fut_mean_pctr"),
        pl.when(pl.col("idx_day") > 0)
        .then(pl.col("past_sum_pctr") / pl.col("idx_day").clip(lower_bound=1))
        .otherwise(None)
        .alias("past_mean_pctr"),
        (pl.col("next1_pctr") - pl.col("pctr")).alias("d_next1_pctr"),
        (pl.col("next2_pctr") - pl.col("pctr")).alias("d_next2_pctr"),
        (pl.col("next1_logit") - pl.col("logit_pctr")).alias("d_next1_logit"),
        ((pl.col("next1_pctr") - pl.col("pctr")) / (pl.col("pctr") + 0.01)).alias("d_next1_pctr_rel"),
        (pl.col("fut_max_pctr") - pl.col("pctr")).alias("d_fut_max_pctr"),
        (pl.col("fut_min_pctr") - pl.col("pctr")).alias("d_fut_min_pctr"),
        ((pl.col("next1_age") - pl.col("item_age_days")) * 24.0).clip(0.0, 24.0).alias("dt_next1_h"),
        (pl.col("pctr") - pl.col("prev1_pctr")).alias("d_prev1_pctr"),
        (pl.col("logit_pctr") - pl.col("prev1_logit")).alias("d_prev1_logit"),
        (pl.col("pctr") - pl.col("past_min_pctr")).alias("d_past_min_pctr"),
        (pl.col("pctr") - pl.col("past_max_pctr")).alias("d_past_max_pctr"),
        ((pl.col("item_age_days") - pl.col("prev1_age")) * 24.0).clip(0.0, 24.0).log1p().alias("dt_prev1_logh"),
        (pl.col("next1_pctr_rank") - pl.col("pctr_ws_pct_rank")).alias("next_pctr_ws_rank_diff"),
        pl.when(pl.col("next1_price").is_not_null())
        .then((pl.col("next1_price") != pl.col("price")).cast(pl.Float32))
        .otherwise(0.0)
        .alias("price_changed_next"),
        pl.when(pl.col("next1_query").is_not_null())
        .then((pl.col("next1_query") == pl.col("query")).cast(pl.Float32))
        .otherwise(0.0)
        .alias("same_query_next"),
        pl.when(pl.col("prev1_query").is_not_null())
        .then((pl.col("prev1_query") == pl.col("query")).cast(pl.Float32))
        .otherwise(0.0)
        .alias("same_query_prev"),
    ]).with_columns([
        (pl.col("fut_mean_pctr") - pl.col("pctr")).alias("d_fut_mean_pctr"),
        (pl.col("pctr") - pl.col("past_mean_pctr")).alias("d_past_mean_pctr"),
        pl.col("dt_next1_h").log1p().alias("dt_next1_logh"),
        (pl.col("d_next1_pctr") / (pl.col("dt_next1_h") + 0.05)).alias("d_next1_pctr_rate"),
        pl.when(pl.col("next1_pctr").is_null())
        .then(None)
        .when(pl.col("dt_next1_h") <= 1.0)
        .then(pl.col("d_next1_pctr"))
        .otherwise(0.0)
        .alias("d_next1_pctr_fast1h"),
        (pl.col("d_next1_pctr").fill_null(0.0) - pl.col("d_prev1_pctr").fill_null(0.0)).alias("jump_after_vs_before"),
        # Уникальные суррогатные ключи для null-строк, чтобы никогда не группировать null вместе
        pl.when(pl.col("next1_sid").is_not_null())
        .then(pl.col("next1_sid"))
        .otherwise(pl.concat_str([pl.lit("__N_"), pl.col("__row_id").cast(pl.Utf8)]))
        .alias("_pair_key_next"),
        pl.when(pl.col("prev1_sid").is_not_null())
        .then(pl.col("prev1_sid"))
        .otherwise(pl.concat_str([pl.lit("__P_"), pl.col("__row_id").cast(pl.Utf8)]))
        .alias("_pair_key_prev"),
    ])

    # Search-to-search session pair features
    w_pair_next = ["search_id", "_pair_key_next"]
    w_pair_prev = ["search_id", "_pair_key_prev"]
    d = d.with_columns([
        pl.when(pl.col("next1_sid").is_not_null()).then(pl.len().over(w_pair_next)).otherwise(0).alias("pair_n"),
        pl.col("d_next1_pctr").sum().over(w_pair_next).alias("_pair_sum_next"),
        pl.col("d_next1_pctr").median().over(w_pair_next).alias("_pair_med_next"),
        pl.col("d_next1_pctr").mean().over(w_pair_next).alias("_pair_mean_next"),
        pl.col("d_next1_pctr").std(ddof=0).over(w_pair_next).alias("_pair_std_next"),
        pl.when(pl.col("prev1_sid").is_not_null()).then(pl.len().over(w_pair_prev)).otherwise(0).alias("ppair_n"),
        pl.col("d_prev1_pctr").sum().over(w_pair_prev).alias("_pair_sum_prev"),
    ]).with_columns([
        (pl.col("pair_n") / pl.col("search_size").clip(lower_bound=1.0)).alias("next_pair_share"),
        pl.when(pl.col("next1_sid").is_not_null() & (pl.col("pair_n") >= 2))
        .then(pl.col("d_next1_pctr") - (pl.col("_pair_sum_next") - pl.col("d_next1_pctr")) / (pl.col("pair_n") - 1).clip(lower_bound=1))
        .otherwise(None)
        .alias("d_next1_pair_loo_adj"),
        pl.when(pl.col("next1_sid").is_not_null() & (pl.col("pair_n") >= 3))
        .then(pl.col("d_next1_pctr") - pl.col("_pair_med_next"))
        .otherwise(None)
        .alias("d_next1_pair_med_adj"),
        pl.when(pl.col("next1_sid").is_not_null() & (pl.col("pair_n") >= 3) & (pl.col("_pair_std_next") > 1e-6))
        .then((pl.col("d_next1_pctr") - pl.col("_pair_mean_next")) / pl.col("_pair_std_next").clip(lower_bound=1e-6))
        .otherwise(None)
        .alias("d_next1_pair_zscore"),
        pl.when(pl.col("prev1_sid").is_not_null() & (pl.col("ppair_n") >= 2))
        .then(pl.col("d_prev1_pctr") - (pl.col("_pair_sum_prev") - pl.col("d_prev1_pctr")) / (pl.col("ppair_n") - 1).clip(lower_bound=1))
        .otherwise(None)
        .alias("d_prev1_pair_loo_adj"),
        (pl.col("pair_n").max().over("search_id") >= 2).cast(pl.Float32).alias("search_has_succ"),
    ]).with_columns([
        ((pl.col("search_has_succ") > 0.5) & (pl.col("has_next_day") < 0.5)).cast(pl.Float32).alias("item_gone_in_succ"),
        # Заполненные нулём сигналы для ранжирования внутри выдачи
        pl.col("d_next1_pctr").fill_null(0.0).alias("_s_d_next1_pctr"),
        pl.col("d_next1_sameq_pctr").fill_null(0.0).alias("_s_d_next1_sameq_pctr"),
        pl.col("d_next1_pair_loo_adj").fill_null(0.0).alias("_s_d_next1_pair_loo_adj"),
        pl.col("d_fut_max_pctr").fill_null(0.0).alias("_s_d_fut_max_pctr"),
    ])

    # Within-search относительные ранги по 4 ключевым сигналам
    n_s = pl.len().over("search_id")
    ws_exprs = [
        pl.col("_s_d_next1_pctr").max().over("search_id").alias("search_max_d_next1_pctr"),
        pl.col("_s_d_next1_sameq_pctr").max().over("search_id").alias("search_max_d_next1_sameq"),
        pl.col("has_next_day").mean().over("search_id").alias("search_frac_has_next"),
    ]
    for base_name in ["d_next1_pctr", "d_next1_sameq_pctr", "d_next1_pair_loo_adj", "d_fut_max_pctr"]:
        src = f"_s_{base_name}"
        rk = pl.col(src).rank(method="average", descending=True).over("search_id")
        mu = pl.col(src).mean().over("search_id")
        sd = pl.col(src).std(ddof=0).over("search_id")
        mx = pl.col(src).max().over("search_id")
        ws_exprs.extend([
            pl.when(n_s > 1).then((rk - 1.0) / (n_s - 1).clip(lower_bound=1)).otherwise(0.0).alias(f"{base_name}_ws_pct_rank"),
            pl.when(sd > 1e-6).then((pl.col(src) - mu) / sd.clip(lower_bound=1e-6)).otherwise(0.0).alias(f"{base_name}_ws_zscore"),
            (pl.col(src) - mx).alias(f"{base_name}_diff_ws_max"),
        ])

    d = d.with_columns(ws_exprs)

    feat_cols = [
        "has_next_day", "has_prev_day", "is_single_day", "chrono_frac_day",
        "d_day_max_pctr", "d_day_min_pctr", "day_pctr_std",
        "d_next1_pctr", "d_next2_pctr", "d_next1_logit", "d_next1_pctr_rel",
        "d_fut_max_pctr", "d_fut_mean_pctr", "d_fut_min_pctr",
        "dt_next1_logh", "d_next1_pctr_rate", "d_next1_pctr_fast1h",
        "d_prev1_pctr", "d_prev1_logit", "d_past_min_pctr", "d_past_max_pctr", "d_past_mean_pctr",
        "dt_prev1_logh", "jump_after_vs_before",
        "next_pctr_ws_rank_diff", "price_changed_next", "same_query_next", "same_query_prev",
        "d_next1_sameq_pctr", "d_next1_sameq_logit", "d_prev1_sameq_pctr",
        "d_fut_max_sameq_pctr", "d_day_q_max_pctr", "d_day_q_mean_pctr",
        "next_pair_share", "d_next1_pair_loo_adj", "d_next1_pair_med_adj",
        "d_next1_pair_zscore", "d_prev1_pair_loo_adj",
        "search_has_succ", "item_gone_in_succ",
        "search_max_d_next1_pctr", "search_max_d_next1_sameq", "search_frac_has_next",
        "d_next1_pctr_ws_pct_rank", "d_next1_pctr_ws_zscore", "d_next1_pctr_diff_ws_max",
        "d_next1_sameq_pctr_ws_pct_rank", "d_next1_sameq_pctr_ws_zscore", "d_next1_sameq_pctr_diff_ws_max",
        "d_next1_pair_loo_adj_ws_pct_rank", "d_next1_pair_loo_adj_ws_zscore", "d_next1_pair_loo_adj_diff_ws_max",
        "d_fut_max_pctr_ws_pct_rank", "d_fut_max_pctr_ws_zscore", "d_fut_max_pctr_diff_ws_max",
    ]

    # Восстанавливаем исходный порядок строк и приводим к Float32 без ±inf
    out_pl = (
        d.sort("__row_id")
        .select([
            pl.when(pl.col(c).cast(pl.Float32).is_infinite())
            .then(None)
            .otherwise(pl.col(c).cast(pl.Float32))
            .alias(c)
            for c in feat_cols
        ])
    )
    del d
    gc.collect()

    assert len(out_pl) == n_rows, f"Row count mismatch: {len(out_pl)} != {n_rows}"
    out_pd = out_pl.to_pandas()
    del out_pl
    gc.collect()

    arr_chk = out_pd.to_numpy()
    assert not np.isinf(arr_chk).any(), "Detected Inf values in Group F2+"
    del arr_chk

    out_pd.to_parquet(cache_path, index=False)
    print(f"Saved {cache_path}: shape={out_pd.shape}")
    return out_pd


if __name__ == "__main__":
    t0 = time.time()
    req_cols = ["search_id", "item_id", "day", "pctr", "item_age_days", "price", "query"]

    tr_meta = load_train(req_cols)
    gb_tr = pd.read_parquet(CACHE_DIR / "group_b_train.parquet", columns=["pctr_ws_pct_rank", "search_size"])
    f2p_tr = build_group_f2plus(tr_meta, gb_tr, "train", force=True)
    print(f"Train F2+ done: {f2p_tr.shape}, NaN cols={(f2p_tr.isna().sum() > 0).sum()}/{f2p_tr.shape[1]}, t={time.time()-t0:.1f}s")
    del tr_meta, gb_tr, f2p_tr
    gc.collect()

    t1 = time.time()
    te_meta = load_test(req_cols)
    gb_te = pd.read_parquet(CACHE_DIR / "group_b_test.parquet", columns=["pctr_ws_pct_rank", "search_size"])
    f2p_te = build_group_f2plus(te_meta, gb_te, "test", force=True)
    print(f"Test F2+ done: {f2p_te.shape}, NaN cols={(f2p_te.isna().sum() > 0).sum()}/{f2p_te.shape[1]}, t={time.time()-t1:.1f}s")
    del te_meta, gb_te, f2p_te
    gc.collect()

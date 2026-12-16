"""Feature Engineering v2: Group F1 (text_v2_interactions) и Group F2 (within_day_item_query_stats).
RAM-safe: однопоточный потоковый расчёт char n-grams без ProcessPoolExecutor (< 2.5 GB ОЗУ).
"""
from __future__ import annotations

import gc
import re
from functools import lru_cache
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import polars as pl

from .config import CACHE_DIR
from .features import _tokenize_and_prepare, _ws_rel_exprs

_KW_PATTERNS = {
    "kw_new": re.compile(r"(?:\bновы[йяе]\b|\bновье\b|\bне\s+пользовал|\bв\s+пленк|\bзапечатан)", re.IGNORECASE),
    "kw_orig": re.compile(r"(?:\bоригинал|\boriginal\b|\bрст\b|\beac\b)", re.IGNORECASE),
    "kw_quality": re.compile(r"(?:коробк|чек|гаранти|идеал|отличн)", re.IGNORECASE),
    "kw_urgent": re.compile(r"(?:срочно|торг)", re.IGNORECASE),
    "kw_delivery": re.compile(r"(?:доставк|авито)", re.IGNORECASE),
    "kw_used": re.compile(r"(?:\bб/у\b|\bб\.у\b|\bбу\b)", re.IGNORECASE),
    "kw_parts": re.compile(r"(?:ремонт|запчаст|сломан|нерабоч|разбор|дефект|бит|трещин)", re.IGNORECASE),
    "kw_replica": re.compile(r"(?:копи|реплик|аналог)", re.IGNORECASE),
    "kw_rent": re.compile(r"(?:аренд|прокат|посуточн)", re.IGNORECASE),
}
_PUNCT_RE = re.compile(r"[!?,.;:/()\-+]")


def _char_ngrams(s: str, n: int) -> frozenset:
    if not s:
        return frozenset()
    if len(s) < n:
        return frozenset((s,))
    return frozenset(s[i : i + n] for i in range(len(s) - n + 1))


def _compute_char_overlap_stream(
    first_pairs: np.ndarray,
    q_cleaned: List[str],
    t_cleaned: List[str],
) -> np.ndarray:
    """Однопоточный RAM-безопасный расчёт char 3/4-gram overlap на уникальных парах."""
    q_c3 = [_char_ngrams(s, 3) for s in q_cleaned]
    q_c4 = [_char_ngrams(s, 4) for s in q_cleaned]

    @lru_cache(maxsize=32768)
    def _t_grams(ti: int) -> Tuple[frozenset, frozenset]:
        s = t_cleaned[ti]
        return _char_ngrams(s, 3), _char_ngrams(s, 4)

    mat = np.full((len(first_pairs), 4), np.nan, dtype=np.float32)
    for i, (qi, ti) in enumerate(first_pairs):
        a3 = q_c3[int(qi)]
        a4 = q_c4[int(qi)]
        if not a3 and not a4:
            continue
        b3, b4 = _t_grams(int(ti))
        if a3 and b3:
            inter3 = len(a3 & b3)
            union3 = len(a3 | b3)
            mat[i, 0] = inter3 / len(a3)
            mat[i, 1] = inter3 / union3 if union3 else 0.0
        if a4 and b4:
            inter4 = len(a4 & b4)
            union4 = len(a4 | b4)
            mat[i, 2] = inter4 / len(a4)
            mat[i, 3] = inter4 / union4 if union4 else 0.0

    _t_grams.cache_clear()
    return mat


def _compute_corpus_bm25(
    q_codes: np.ndarray,
    t_codes: np.ndarray,
    q_toks_int: List[Tuple[int, ...]],
    t_toks_int: List[Tuple[int, ...]],
    n_tr: int,
    k1: float = 1.2,
    b: float = 0.75,
) -> np.ndarray:
    """Считает BM25 по глобальному корпусному IDF (DF оценивается только по train-заголовкам)."""
    df_counts: Dict[int, int] = {}
    total_len_tr = 0
    t_tr_codes = t_codes[:n_tr]

    tr_t_freq = np.bincount(t_tr_codes, minlength=len(t_toks_int))
    for tid, cnt in enumerate(tr_t_freq):
        if cnt == 0:
            continue
        tt = t_toks_int[tid]
        total_len_tr += int(cnt) * len(tt)
        for tok in set(tt):
            df_counts[tok] = df_counts.get(tok, 0) + int(cnt)

    avgdl = total_len_tr / max(1, n_tr)
    idfs: Dict[int, float] = {
        tok: float(np.log((n_tr - df + 0.5) / (df + 0.5) + 1.0))
        for tok, df in df_counts.items()
    }
    default_idf = float(np.log((n_tr + 0.5) / 0.5 + 1.0))

    t_tf_dicts: List[Dict[int, int]] = []
    t_norms: List[float] = []
    for tt in t_toks_int:
        d: Dict[int, int] = {}
        for tok in tt:
            d[tok] = d.get(tok, 0) + 1
        t_tf_dicts.append(d)
        t_norms.append(1.0 - b + b * (len(tt) / avgdl))

    pair_key = q_codes.astype(np.int64) * 10_000_000 + t_codes.astype(np.int64)
    pair_codes, _ = pd.factorize(pd.Series(pair_key), sort=False)
    first_pairs = pd.DataFrame({"q": q_codes, "t": t_codes}).drop_duplicates().to_numpy(dtype=np.int32)

    pair_scores = np.zeros(len(first_pairs), dtype=np.float32)
    for idx, (qi, ti) in enumerate(first_pairs):
        qt = q_toks_int[int(qi)]
        if not qt:
            continue
        tf_d = t_tf_dicts[int(ti)]
        if not tf_d:
            continue
        nl = t_norms[int(ti)]
        sc = 0.0
        for tok in set(qt):
            f = tf_d.get(tok, 0)
            if f > 0:
                sc += idfs.get(tok, default_idf) * (f * (k1 + 1.0)) / (f + k1 * nl)
        pair_scores[idx] = sc

    return pair_scores[pair_codes]


def _compute_ws_consensus(
    search_ids: np.ndarray,
    t_codes: np.ndarray,
    t_toks_int: List[Tuple[int, ...]],
) -> np.ndarray:
    """Средняя доля *других* заголовков в той же выдаче, содержащих слова данного заголовка."""
    n = len(search_ids)
    out = np.zeros(n, dtype=np.float32)
    breaks = np.flatnonzero(np.r_[True, search_ids[1:] != search_ids[:-1], True])
    t_unique_sets = [set(tt) for tt in t_toks_int]

    for k in range(len(breaks) - 1):
        a, b = int(breaks[k]), int(breaks[k + 1])
        N = b - a
        if N <= 1:
            continue
        df: Dict[int, int] = {}
        sets = []
        for r in range(a, b):
            s = t_unique_sets[int(t_codes[r])]
            sets.append(s)
            for tok in s:
                df[tok] = df.get(tok, 0) + 1
        denom = float(N - 1)
        for off, s in enumerate(sets):
            if not s:
                continue
            out[a + off] = sum((df[tok] - 1) / denom for tok in s) / len(s)
    return out


def build_group_f1(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    ga_tr: pd.DataFrame,
    ga_te: pd.DataFrame,
    gb_tr: pd.DataFrame,
    gb_te: pd.DataFrame,
    gc_tr: pd.DataFrame,
    gc_te: pd.DataFrame,
    force: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Группа F1: корпусный BM25, char 3/4-gram overlap, маркеры качества/интента, консенсус выдачи и cross-взаимодействия."""
    tr_cache = CACHE_DIR / "group_f1_train.parquet"
    te_cache = CACHE_DIR / "group_f1_test.parquet"
    if tr_cache.exists() and te_cache.exists() and not force:
        return pd.read_parquet(tr_cache), pd.read_parquet(te_cache)

    n_tr = len(train_df)
    all_q = pd.concat([train_df["query"], test_df["query"]], ignore_index=True)
    all_t = pd.concat([train_df["title"], test_df["title"]], ignore_index=True)
    q_codes, q_uniques = pd.factorize(all_q, sort=False)
    t_codes, t_uniques = pd.factorize(all_t, sort=False)
    del all_q, all_t

    q_cleaned, _, q_lem, _, _ = _tokenize_and_prepare(list(q_uniques))
    t_cleaned, t_raw, t_lem, _, _ = _tokenize_and_prepare(list(t_uniques))

    vocab: Dict[str, int] = {}
    def _to_ids(tok_lists):
        res = []
        for toks in tok_lists:
            ids = []
            for w in toks:
                if w not in vocab:
                    vocab[w] = len(vocab)
                ids.append(vocab[w])
            res.append(tuple(ids))
        return res

    q_lem_ids = _to_ids(q_lem)
    t_lem_ids = _to_ids(t_lem)
    del q_lem, t_lem, vocab

    # 1. Corpus-IDF BM25
    bm25_corp_all = _compute_corpus_bm25(q_codes, t_codes, q_lem_ids, t_lem_ids, n_tr=n_tr)

    # 2. Однопоточный потоковый char 3/4-gram overlap (без ProcessPoolExecutor)
    pair_key = q_codes.astype(np.int64) * 10_000_000 + t_codes.astype(np.int64)
    pair_codes, _ = pd.factorize(pd.Series(pair_key), sort=False)
    del pair_key
    first_pairs = pd.DataFrame({"q": q_codes, "t": t_codes}).drop_duplicates().to_numpy(dtype=np.int32)
    char_mat_uniq = _compute_char_overlap_stream(first_pairs, q_cleaned, t_cleaned)
    char_mat = char_mat_uniq[pair_codes]
    del char_mat_uniq, pair_codes, first_pairs
    gc.collect()

    # 3. Маркеры качества и интента на уникальных строках
    t_qual = np.zeros((len(t_uniques), 14), dtype=np.float32)
    kw_names = list(_KW_PATTERNS.keys())
    for i, (raw_s, cl_s, tok_r) in enumerate(zip(t_uniques, t_cleaned, t_raw)):
        alpha_chars = [ch for ch in raw_s if ch.isalpha()]
        n_alpha = len(alpha_chars)
        t_qual[i, 0] = sum(1 for ch in alpha_chars if ch.isupper()) / n_alpha if n_alpha else 0.0
        t_qual[i, 1] = sum(1 for ch in raw_s if ch.isdigit())
        t_qual[i, 2] = len(_PUNCT_RE.findall(raw_s))
        t_qual[i, 3] = sum(len(w) for w in tok_r) / len(tok_r) if tok_r else 0.0
        t_qual[i, 4] = len(set(tok_r)) / len(tok_r) if tok_r else 0.0
        for j, kn in enumerate(kw_names):
            t_qual[i, 5 + j] = 1.0 if _KW_PATTERNS[kn].search(cl_s) else 0.0

    mismatch_kws = ["kw_parts", "kw_rent", "kw_replica", "kw_used"]
    q_kw = np.zeros((len(q_uniques), len(mismatch_kws)), dtype=np.float32)
    for i, cl_s in enumerate(q_cleaned):
        for j, kn in enumerate(mismatch_kws):
            q_kw[i, j] = 1.0 if _KW_PATTERNS[kn].search(cl_s) else 0.0

    t_qual_full = t_qual[t_codes]
    q_kw_full = q_kw[q_codes]
    del t_qual, q_kw, q_cleaned, t_cleaned, t_raw, q_uniques, t_uniques

    # 4. Within-search title consensus
    cons_tr = _compute_ws_consensus(train_df["search_id"].to_numpy(), t_codes[:n_tr], t_lem_ids)
    cons_te = _compute_ws_consensus(test_df["search_id"].to_numpy(), t_codes[n_tr:], t_lem_ids)
    del q_codes, t_codes, q_lem_ids, t_lem_ids
    gc.collect()

    def _assemble(sids: np.ndarray, sl: slice, cons: np.ndarray, ga: pd.DataFrame, gb: pd.DataFrame, gc_d: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame({
            "bm25_corpus": bm25_corp_all[sl],
            "char3_q_recall": char_mat[sl, 0],
            "char3_jaccard": char_mat[sl, 1],
            "char4_q_recall": char_mat[sl, 2],
            "char4_jaccard": char_mat[sl, 3],
            "title_upper_ratio": t_qual_full[sl, 0],
            "title_digit_count": t_qual_full[sl, 1],
            "title_punct_count": t_qual_full[sl, 2],
            "title_avg_word_len": t_qual_full[sl, 3],
            "title_unique_word_ratio": t_qual_full[sl, 4],
            "title_ws_consensus": cons,
        })
        for j, kn in enumerate(kw_names):
            out[kn] = t_qual_full[sl, 5 + j]
        for j, mk in enumerate(["parts", "rent", "replica", "used"]):
            t_col = out[f"kw_{mk}"].to_numpy()
            out[f"mismatch_{mk}"] = ((t_col > 0.5) & (q_kw_full[sl, j] < 0.5)).astype(np.float32)

        pl_f = pl.DataFrame({
            "search_id": sids,
            "bm25_corpus": out["bm25_corpus"].to_numpy(),
            "char3_q_recall": out["char3_q_recall"].to_numpy(),
            "char4_q_recall": out["char4_q_recall"].to_numpy(),
            "title_ws_consensus": out["title_ws_consensus"].to_numpy(),
        })
        n_s = pl.len().over("search_id")
        def _ws_pct(c: str) -> pl.Expr:
            rk = pl.col(c).rank(method="average", descending=True).over("search_id")
            return pl.when(n_s > 1).then((rk - 1.0) / (n_s - 1.0)).otherwise(0.0).cast(pl.Float32).alias(f"{c}_ws_pct_rank")
        def _ws_z(c: str) -> pl.Expr:
            mu = pl.col(c).mean().over("search_id")
            sd = pl.col(c).std(ddof=0).over("search_id")
            return pl.when(sd > 1e-6).then((pl.col(c) - mu) / sd).otherwise(0.0).cast(pl.Float32).alias(f"{c}_ws_zscore")

        ws = pl_f.select([
            *_ws_rel_exprs("bm25_corpus", ascending=False),
            (pl.col("bm25_corpus") - pl.col("bm25_corpus").max().over("search_id")).cast(pl.Float32).alias("bm25_corpus_diff_max"),
            pl.col("char3_q_recall").rank(method="average", descending=True).over("search_id").cast(pl.Float32).alias("char3_q_recall_ws_rank"),
            _ws_pct("char3_q_recall"),
            _ws_z("char3_q_recall"),
            _ws_pct("char4_q_recall"),
            _ws_z("char4_q_recall"),
            pl.when(n_s > 1).then((pl.col("title_ws_consensus").rank(method="average", descending=True).over("search_id") - 1.0) / (n_s - 1.0)).otherwise(0.0).cast(pl.Float32).alias("title_ws_consensus_pct_rank"),
            pl.when(pl.col("title_ws_consensus").std(ddof=0).over("search_id") > 1e-6).then((pl.col("title_ws_consensus") - pl.col("title_ws_consensus").mean().over("search_id")) / pl.col("title_ws_consensus").std(ddof=0).over("search_id")).otherwise(0.0).cast(pl.Float32).alias("title_ws_consensus_zscore"),
        ]).to_pandas()
        out = pd.concat([out, ws], axis=1)

        out["pctr_x_bm25"] = (gb["pctr_ws_zscore"].to_numpy() * gc_d["bm25_ws_ws_zscore"].to_numpy()).astype(np.float32)
        out["pctr_x_fuzzy"] = (gb["pctr_ws_zscore"].to_numpy() * gc_d["fuzzy_tok_mean_ws_zscore"].to_numpy()).astype(np.float32)
        out["pctr_ratio_x_lem_recall"] = (gb["pctr_ratio_max"].to_numpy() * gc_d["lem_query_recall"].to_numpy()).astype(np.float32)
        out["rank_diff_pctr_bm25"] = (gb["pctr_ws_pct_rank"].to_numpy() - gc_d["bm25_ws_ws_pct_rank"].to_numpy()).astype(np.float32)
        out["rank_diff_pctr_fuzzy"] = (gb["pctr_ws_pct_rank"].to_numpy() - gc_d["fuzzy_tok_mean_ws_pct_rank"].to_numpy()).astype(np.float32)
        out["rank_diff_pctr_price"] = (gb["pctr_ws_pct_rank"].to_numpy() - gb["log1p_price_ws_pct_rank"].to_numpy()).astype(np.float32)
        has_iv = np.nan_to_num(ga["has_item_view"].to_numpy(), nan=0.0)
        out["has_item_view_x_pctr"] = (has_iv * gb["pctr_ws_zscore"].to_numpy()).astype(np.float32)
        out["pctr_per_logprice"] = (ga["logit_pctr"].to_numpy() / (ga["log1p_price"].to_numpy() + 1.0)).astype(np.float32)
        return out

    f1_tr = _assemble(train_df["search_id"].to_numpy(), slice(0, n_tr), cons_tr, ga_tr, gb_tr, gc_tr)
    f1_te = _assemble(test_df["search_id"].to_numpy(), slice(n_tr, None), cons_te, ga_te, gb_te, gc_te)
    del bm25_corp_all, char_mat, t_qual_full, q_kw_full, cons_tr, cons_te
    gc.collect()

    f1_tr.to_parquet(tr_cache, index=False)
    f1_te.to_parquet(te_cache, index=False)
    return f1_tr, f1_te


def build_group_f2(
    df_meta: pd.DataFrame,
    gb_df: pd.DataFrame,
    split_name: str,
    force: bool = False,
) -> pd.DataFrame:
    """Группа F2: внутридневные статистики по item_id и query, нормированные на объём дня (zero leakage)."""
    cache_path = CACHE_DIR / f"group_f2_{split_name}.parquet"
    if cache_path.exists() and not force:
        return pd.read_parquet(cache_path)

    pl_d = pl.DataFrame({
        "search_id": df_meta["search_id"].to_numpy(),
        "item_id": df_meta["item_id"].to_numpy(),
        "day": df_meta["day"].to_numpy(),
        "query": df_meta["query"].to_numpy(),
        "pctr": df_meta["pctr"].to_numpy(),
        "pctr_ws_pct_rank": gb_df["pctr_ws_pct_rank"].to_numpy(),
        "search_size": gb_df["search_size"].to_numpy(),
    })

    n_rows_day = pl.len().over("day")
    n_searches_day = pl.col("search_id").n_unique().over("day")
    item_day_cnt = pl.len().over(["day", "item_id"])
    item_day_mean_pctr = pl.col("pctr").mean().over(["day", "item_id"])
    item_day_mean_rank = pl.col("pctr_ws_pct_rank").mean().over(["day", "item_id"])
    item_day_q_uniq = pl.col("query").n_unique().over(["day", "item_id"])

    q_day_cnt = pl.len().over(["day", "query"])
    q_day_mean_pctr = pl.col("pctr").mean().over(["day", "query"])
    q_day_mean_size = pl.col("search_size").mean().over(["day", "query"])

    base = pl_d.with_columns([
        (item_day_cnt / n_searches_day).cast(pl.Float32).alias("item_day_imp_rate"),
        item_day_mean_rank.cast(pl.Float32).alias("item_day_mean_pctr_ws_pct_rank"),
        (pl.col("pctr") - item_day_mean_pctr).cast(pl.Float32).alias("item_day_pctr_diff_own"),
        (pl.col("pctr_ws_pct_rank") - item_day_mean_rank).cast(pl.Float32).alias("item_day_pctr_rank_diff_own"),
        (item_day_q_uniq / item_day_cnt).cast(pl.Float32).alias("item_day_query_diversity"),
        (q_day_cnt / n_rows_day).cast(pl.Float32).alias("query_day_imp_rate"),
        q_day_mean_pctr.cast(pl.Float32).alias("query_day_mean_pctr"),
        q_day_mean_size.cast(pl.Float32).alias("query_day_mean_size"),
    ])

    res = base.select([
        "item_day_imp_rate",
        "item_day_mean_pctr_ws_pct_rank",
        "item_day_pctr_diff_own",
        "item_day_pctr_rank_diff_own",
        "item_day_query_diversity",
        "query_day_imp_rate",
        "query_day_mean_pctr",
        "query_day_mean_size",
        *_ws_rel_exprs("item_day_imp_rate", ascending=False)[1:],
        *_ws_rel_exprs("item_day_mean_pctr_ws_pct_rank", ascending=True)[1:],
    ]).to_pandas()

    res.to_parquet(cache_path, index=False)
    return res

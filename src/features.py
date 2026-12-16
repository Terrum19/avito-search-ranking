"""Модульный кешируемый пайплайн генерации признаков (Группы A, B, C, D, E)."""
from __future__ import annotations

import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

import numpy as np
import polars as pl
import pandas as pd
import pymorphy3
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

from .config import CACHE_DIR, N_THREADS, RAW_FEATURE_COLS, SEED

_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+")
_HIDDEN_RE = re.compile(r"\[скрыто\]", re.IGNORECASE)

_CYR_TO_LAT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}
_TRANS_TABLE = str.maketrans(_CYR_TO_LAT)


def _translit(word: str) -> str:
    return word.translate(_TRANS_TABLE)


# ==============================================================================
# Группа A: raw_clean — базовые признаки и сдвигоустойчивые преобразования истории
# ==============================================================================

def build_group_a_raw_clean(df: pd.DataFrame, split_name: str, force: bool = False) -> pd.DataFrame:
    """Группа A: исходные 15 признаков + чистые преобразования цен, pctr, давности и флагов текста.

    Зачем:
    - log1p(price), log1p(item_age_days), logit(pctr) убирают тяжёлые хвосты и выравнивают шкалу.
    - user_item_minus_logcat_hours = user_item_hours_since_view - user_logcat_hours_since_view
      компенсирует «заморозку» истории на днях 9–12 теста (оба числа растут синхронно, разность стабильна).
    - Доли просмотров объявления в истории пользователя выделяют явный возвратный интерес.
    """
    cache_path = CACHE_DIR / f"group_a_{split_name}.parquet"
    if cache_path.exists() and not force:
        return pd.read_parquet(cache_path)

    out = pd.DataFrame(index=df.index)
    for col in RAW_FEATURE_COLS:
        if col in ("category", "location_id"):
            out[col] = df[col].to_numpy(dtype=np.int32)
        else:
            out[col] = df[col].to_numpy(dtype=np.float32)

    price = np.clip(df["price"].to_numpy(dtype=np.float64), 0.0, None)
    age = np.clip(df["item_age_days"].to_numpy(dtype=np.float64), 0.0, None)
    pctr = np.clip(df["pctr"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)

    out["price_is_zero"] = (price == 0.0).astype(np.float32)
    out["log1p_price"] = np.log1p(price).astype(np.float32)
    out["log1p_item_age"] = np.log1p(age).astype(np.float32)
    out["logit_pctr"] = np.log(pctr / (1.0 - pctr)).astype(np.float32)

    u_views = df["user_views_7d"].to_numpy(dtype=np.float32)
    u_item_views = df["user_item_views_7d"].to_numpy(dtype=np.float32)
    u_cat_views = df["user_logcat_views_7d"].to_numpy(dtype=np.float32)

    out["has_item_view"] = np.where(np.isnan(u_item_views), np.nan, (u_item_views > 0).astype(np.float32))
    out["user_item_view_share"] = (u_item_views / (u_views + 1.0)).astype(np.float32)
    out["user_item_logcat_view_share"] = (u_item_views / (u_cat_views + 1.0)).astype(np.float32)
    out["log1p_user_views_7d"] = np.log1p(np.clip(u_views, 0.0, None)).astype(np.float32)
    out["log1p_user_logcat_views_7d"] = np.log1p(np.clip(u_cat_views, 0.0, None)).astype(np.float32)

    h_item = df["user_item_hours_since_view"].to_numpy(dtype=np.float32)
    h_cat = df["user_logcat_hours_since_view"].to_numpy(dtype=np.float32)
    diff_h = (h_item - h_cat).astype(np.float32)
    out["user_item_minus_logcat_hours"] = diff_h
    out["user_item_hours_is_recent_in_cat"] = np.where(np.isnan(diff_h), np.nan, (diff_h <= 1.0).astype(np.float32))

    u_med_p = np.clip(df["user_logcat_median_view_price_7d"].to_numpy(dtype=np.float64), 0.0, None)
    out["price_minus_user_median"] = (np.log1p(price) - np.log1p(u_med_p)).astype(np.float32)

    q_s = df["query"].astype(str)
    t_s = df["title"].astype(str)
    out["query_is_empty"] = (q_s.str.strip() == "").to_numpy(dtype=np.float32)
    out["title_is_empty"] = (t_s.str.strip() == "").to_numpy(dtype=np.float32)
    out["query_has_hidden"] = q_s.str.contains("[скрыто]", regex=False).to_numpy(dtype=np.float32)
    out["title_has_hidden"] = t_s.str.contains("[скрыто]", regex=False).to_numpy(dtype=np.float32)

    out.to_parquet(cache_path, index=False)
    return out


# ==============================================================================
# Группа B: within_search_core — внутривыдачные (listwise) признаки и контекст выдачи
# ==============================================================================

def _ws_rel_exprs(col: str, ascending: bool = False) -> List[pl.Expr]:
    """Создаёт стандартный набор внутривыдачных относительных выражений Polars."""
    prefix = col
    rk = pl.col(col).rank(method="average", descending=not ascending).over("search_id")
    n = pl.len().over("search_id")
    pct_rk = pl.when(n > 1).then((rk - 1.0) / (n - 1.0)).otherwise(0.0)
    mu = pl.col(col).mean().over("search_id")
    sd = pl.col(col).std(ddof=0).over("search_id")
    z = pl.when(sd > 1e-6).then((pl.col(col) - mu) / sd).otherwise(0.0)
    return [
        rk.cast(pl.Float32).alias(f"{prefix}_ws_rank"),
        pct_rk.cast(pl.Float32).alias(f"{prefix}_ws_pct_rank"),
        z.cast(pl.Float32).alias(f"{prefix}_ws_zscore"),
    ]


def build_group_b_within_search(
    df_keys: pd.DataFrame,
    group_a: pd.DataFrame,
    split_name: str,
    force: bool = False,
) -> pd.DataFrame:
    """Группа B: внутривыдачные ранги, z-score, доли и разрывы (listwise) внутри search_id.

    Зачем:
    - Для NDCG@10 важен только порядок внутри выдачи.
    - Внутривыдачные ранги и z-score инвариантны к глобальному сдвигу pctr и истории между train и test.
    - Контекст выдачи (размер, энтропия pctr, разброс цен, число уникальных локаций) позволяет модели
      калибровать уверенность и учитывать конкуренцию между кандидатами.
    """
    cache_path = CACHE_DIR / f"group_b_{split_name}.parquet"
    if cache_path.exists() and not force:
        return pd.read_parquet(cache_path)

    pl_df = pl.DataFrame({
        "_row_idx": np.arange(len(df_keys), dtype=np.int32),
        "search_id": df_keys["search_id"].to_numpy(),
        "item_id": df_keys["item_id"].to_numpy(),
        "pctr": group_a["pctr"].to_numpy(),
        "logit_pctr": group_a["logit_pctr"].to_numpy(),
        "log1p_price": group_a["log1p_price"].to_numpy(),
        "log1p_item_age": group_a["log1p_item_age"].to_numpy(),
        "location_id": group_a["location_id"].to_numpy(),
        "abs_price_vs_user_med": np.abs(group_a["price_vs_user_logcat_median_7d"].to_numpy()),
        "price_vs_user_med": group_a["price_vs_user_logcat_median_7d"].to_numpy(),
        "user_item_views_7d": np.nan_to_num(group_a["user_item_views_7d"].to_numpy(), nan=0.0).astype(np.float32),
        "has_item_view": np.nan_to_num(group_a["has_item_view"].to_numpy(), nan=0.0).astype(np.float32),
        "user_item_hours_since_view": group_a["user_item_hours_since_view"].to_numpy(),
    })

    # Базовые агрегаты выдачи и относительные признаки
    s_size = pl.len().over("search_id")
    pctr_sum = pl.col("pctr").sum().over("search_id")
    pctr_max = pl.col("pctr").max().over("search_id")
    pctr_mean = pl.col("pctr").mean().over("search_id")
    pctr_min = pl.col("pctr").min().over("search_id")
    pctr_share = pl.col("pctr") / (pctr_sum + 1e-8)

    logit_max = pl.col("logit_pctr").max().over("search_id")
    logit_mean = pl.col("logit_pctr").mean().over("search_id")
    softmax_t1 = (pl.col("logit_pctr") - logit_max).exp()
    softmax_t005 = ((pl.col("pctr") - pctr_max) / 0.05).exp()

    lp_med = pl.col("log1p_price").median().over("search_id")
    age_med = pl.col("log1p_item_age").median().over("search_id")

    # Сортируем по (search_id, pctr desc, item_id asc) для точных разрывов (gaps)
    pl_sorted = pl_df.sort(["search_id", "pctr", "item_id"], descending=[False, True, False])
    pctr_prev = pl.col("pctr").shift(1).over("search_id")
    pctr_next = pl.col("pctr").shift(-1).over("search_id")
    pctr_top2_val = pl.col("pctr").top_k(2).last().over("search_id")

    exprs = [
        pl.col("_row_idx"),
        # Контекст выдачи
        s_size.cast(pl.Float32).alias("search_size"),
        pctr_mean.cast(pl.Float32).alias("search_pctr_mean"),
        pl.col("pctr").std(ddof=0).over("search_id").fill_null(0.0).cast(pl.Float32).alias("search_pctr_std"),
        pctr_max.cast(pl.Float32).alias("search_pctr_max"),
        pctr_min.cast(pl.Float32).alias("search_pctr_min"),
        pctr_sum.cast(pl.Float32).alias("search_pctr_sum"),
        (-(pctr_share * (pctr_share + 1e-12).log()).sum().over("search_id")).cast(pl.Float32).alias("search_pctr_entropy"),
        pl.col("log1p_price").mean().over("search_id").cast(pl.Float32).alias("search_logprice_mean"),
        pl.col("log1p_price").std(ddof=0).over("search_id").fill_null(0.0).cast(pl.Float32).alias("search_logprice_std"),
        lp_med.cast(pl.Float32).alias("search_logprice_median"),
        age_med.cast(pl.Float32).alias("search_age_median"),
        pl.col("has_item_view").sum().over("search_id").cast(pl.Float32).alias("search_n_viewed_items"),
        # Относительные признаки pctr
        *_ws_rel_exprs("pctr", ascending=False),
        (pl.col("pctr") / (pctr_max + 1e-8)).cast(pl.Float32).alias("pctr_ratio_max"),
        (pl.col("pctr") / (pctr_mean + 1e-8)).cast(pl.Float32).alias("pctr_ratio_mean"),
        (pl.col("pctr") - pctr_max).cast(pl.Float32).alias("pctr_diff_max"),
        pctr_share.cast(pl.Float32).alias("pctr_share"),
        (pl.col("logit_pctr") - logit_mean).cast(pl.Float32).alias("logit_pctr_diff_mean"),
        (pl.col("logit_pctr") - logit_max).cast(pl.Float32).alias("logit_pctr_diff_max"),
        (pl.col("pctr") - pctr_top2_val).cast(pl.Float32).alias("pctr_gap_top2"),
        (pctr_prev - pl.col("pctr")).fill_null(0.0).cast(pl.Float32).alias("pctr_gap_prev"),
        (pl.col("pctr") - pctr_next).fill_null(0.0).cast(pl.Float32).alias("pctr_gap_next"),
        (softmax_t1 / (softmax_t1.sum().over("search_id") + 1e-8)).cast(pl.Float32).alias("pctr_softmax_t1"),
        (softmax_t005 / (softmax_t005.sum().over("search_id") + 1e-8)).cast(pl.Float32).alias("pctr_softmax_t005"),
        # Относительные признаки цены и возраста
        *_ws_rel_exprs("log1p_price", ascending=True),
        (pl.col("log1p_price") - lp_med).cast(pl.Float32).alias("logprice_diff_median"),
        (pl.col("log1p_price") / (lp_med + 1e-4)).cast(pl.Float32).alias("logprice_ratio_median"),
        *_ws_rel_exprs("log1p_item_age", ascending=True),
        (pl.col("log1p_item_age") - age_med).cast(pl.Float32).alias("age_diff_median"),
        # Пользовательская цена и просмотры внутри выдачи
        pl.col("abs_price_vs_user_med").cast(pl.Float32).alias("abs_price_vs_user_med"),
        *_ws_rel_exprs("abs_price_vs_user_med", ascending=True),
        *_ws_rel_exprs("price_vs_user_med", ascending=True),
        (pl.col("user_item_views_7d") / (pl.col("user_item_views_7d").sum().over("search_id") + 1e-6)).cast(pl.Float32).alias("user_item_views_share_in_search"),
        *_ws_rel_exprs("user_item_views_7d", ascending=False),
        (pl.col("user_item_hours_since_view") == pl.col("user_item_hours_since_view").min().over("search_id")).cast(pl.Float32).fill_null(0.0).alias("is_most_recent_viewed_in_search"),
    ]

    res_pl = pl_sorted.select(exprs).sort("_row_idx").drop("_row_idx")
    res_pd = res_pl.to_pandas()
    res_pd.to_parquet(cache_path, index=False)
    return res_pd


# ==============================================================================
# Группа C: text_rich — богатые текстовые признаки query <-> title + within-search BM25
# ==============================================================================

_PAIR_WORKER_DATA = None


def _init_pair_worker(data):
    global _PAIR_WORKER_DATA
    _PAIR_WORKER_DATA = data


def _compute_pair_chunk(indices: np.ndarray) -> np.ndarray:
    """Вычисляет матрицу парных текстовых признаков для чанка уникальных пар (q_id, t_id)."""
    q_strs, t_strs, q_raw, t_raw, q_lem, t_lem, q_tr, t_tr, q_nums, t_nums = _PAIR_WORKER_DATA
    n = len(indices)
    n_cols = 28
    mat = np.full((n, n_cols), np.nan, dtype=np.float32)

    for idx_out, pair_pos in enumerate(indices):
        qi, ti = pair_pos
        qs = q_strs[qi]
        ts = t_strs[ti]
        ql = len(qs)
        tl = len(ts)

        qr = q_raw[qi]
        tr = t_raw[ti]
        q_nw = len(qr)
        t_nw = len(tr)

        mat[idx_out, 0] = ql
        mat[idx_out, 1] = tl
        mat[idx_out, 2] = q_nw
        mat[idx_out, 3] = t_nw
        mat[idx_out, 4] = tl / (ql + 1.0)
        mat[idx_out, 5] = t_nw / (q_nw + 1.0)
        mat[idx_out, 6] = max(0, t_nw - q_nw)

        if ql == 0 or tl == 0:
            continue

        mat[idx_out, 7] = 1.0 if qs == ts else 0.0
        mat[idx_out, 8] = 1.0 if qs in ts else 0.0
        mat[idx_out, 9] = 1.0 if ts.startswith(qs) else 0.0

        # Сырые множества и позиционность
        t_set = set(tr)
        q_set = set(qr)
        inter_raw = len(q_set & t_set)
        mat[idx_out, 10] = inter_raw
        mat[idx_out, 11] = inter_raw / len(q_set) if q_set else 0.0
        mat[idx_out, 12] = inter_raw / len(t_set) if t_set else 0.0
        union_raw = len(q_set | t_set)
        mat[idx_out, 13] = inter_raw / union_raw if union_raw else 0.0

        # Лемматизированные множества и позиционность
        qle = q_lem[qi]
        tle = t_lem[ti]
        ql_set = set(qle)
        tl_set = set(tle)
        inter_lem = len(ql_set & tl_set)
        mat[idx_out, 14] = inter_lem
        mat[idx_out, 15] = inter_lem / len(ql_set) if ql_set else 0.0
        mat[idx_out, 16] = inter_lem / len(tl_set) if tl_set else 0.0
        union_lem = len(ql_set | tl_set)
        mat[idx_out, 17] = inter_lem / union_lem if union_lem else 0.0
        mat[idx_out, 18] = len(ql_set) - inter_lem

        # Позиционные признаки на леммах
        mat[idx_out, 19] = 1.0 if (qle and qle[0] in tl_set) else 0.0
        mat[idx_out, 20] = 1.0 if (qle and tle and qle[0] == tle[0]) else 0.0

        # Транслит
        qtr_set = set(q_tr[qi])
        ttr_set = set(t_tr[ti])
        inter_tr = len(qtr_set & ttr_set)
        mat[idx_out, 21] = inter_tr / len(qtr_set) if qtr_set else 0.0

        # Числа и коды моделей
        qn = q_nums[qi]
        tn = t_nums[ti]
        if qn:
            num_inter = len(qn & tn)
            mat[idx_out, 22] = num_inter / len(qn)
            mat[idx_out, 23] = 1.0 if (tn and num_inter == 0) else 0.0
        else:
            mat[idx_out, 22] = np.nan
            mat[idx_out, 23] = 0.0

        # Fuzzy string + token-level matching
        mat[idx_out, 24] = fuzz.ratio(qs, ts) / 100.0
        mat[idx_out, 25] = fuzz.partial_ratio(qs, ts) / 100.0
        mat[idx_out, 26] = fuzz.token_set_ratio(qs, ts) / 100.0

        # Per-token fuzzy match по транслиту (ловит и опечатки, и айфон~iphone)
        qtr_list = q_tr[qi]
        ttr_list = t_tr[ti]
        if qtr_list and ttr_list:
            bests = []
            for qw in qtr_list:
                if qw in ttr_set:
                    bests.append(1.0)
                else:
                    best = 0.0
                    for tw in ttr_list:
                        s = fuzz.ratio(qw, tw) / 100.0
                        if s > best:
                            best = s
                    bests.append(best)
            mat[idx_out, 27] = sum(bests) / len(bests)

    return mat


_TEXT_PAIR_COLS = [
    "q_len", "t_len", "q_n_words", "t_n_words", "len_ratio", "word_ratio", "extra_title_words",
    "exact_match", "q_in_t_substr", "t_starts_with_q",
    "raw_matches", "raw_query_recall", "raw_title_precision", "raw_jaccard",
    "lem_matches", "lem_query_recall", "lem_title_precision", "lem_jaccard", "lem_unmatched_q",
    "first_q_in_t", "first_q_is_first_t",
    "tr_query_recall",
    "num_q_recall", "num_mismatch",
    "fuzz_ratio", "fuzz_partial_ratio", "fuzz_token_set_ratio", "fuzzy_tok_mean",
]


def _clean_text(s: str) -> str:
    s = _HIDDEN_RE.sub(" ", s.lower())
    return " ".join(s.split())


def _tokenize_and_prepare(unique_texts: List[str]):
    """Токенизирует уникальные тексты, лемматизирует уникальный словарь через pymorphy3 и строит транслит."""
    cleaned = [_clean_text(s) for s in unique_texts]
    raw_toks = [tuple(_TOKEN_RE.findall(c)) for c in cleaned]

    # Уникальные слова
    vocab = sorted({w for toks in raw_toks for w in toks})
    morph = pymorphy3.MorphAnalyzer()
    lemma_map: Dict[str, str] = {}
    tr_map: Dict[str, str] = {}
    for w in vocab:
        if any("а" <= ch <= "я" or ch == "ё" for ch in w):
            lemma_map[w] = morph.parse(w)[0].normal_form
        else:
            lemma_map[w] = w
        tr_map[w] = _translit(w)

    lem_toks = [tuple(lemma_map[w] for w in toks) for toks in raw_toks]
    tr_toks = [tuple(tr_map[w] for w in toks) for toks in raw_toks]
    num_sets = [frozenset(w for w in toks if any(ch.isdigit() for ch in w)) for toks in raw_toks]
    return cleaned, raw_toks, lem_toks, tr_toks, num_sets


def _compute_within_search_bm25(
    search_ids: np.ndarray,
    q_ids: np.ndarray,
    t_ids: np.ndarray,
    q_toks_int: List[Tuple[int, ...]],
    t_toks_int: List[Tuple[int, ...]],
    k1: float = 1.2,
    b: float = 0.75,
) -> np.ndarray:
    """Считает BM25 внутри каждой поисковой выдачи (корпус = заголовки данной выдачи)."""
    n_rows = len(search_ids)
    bm25_scores = np.zeros(n_rows, dtype=np.float32)

    # Границы выдач (search_ids уже отсортированы!)
    breaks = np.flatnonzero(np.r_[True, search_ids[1:] != search_ids[:-1], True])

    for s_idx in range(len(breaks) - 1):
        start = int(breaks[s_idx])
        end = int(breaks[s_idx + 1])
        N = end - start
        qt = q_toks_int[int(q_ids[start])]
        if not qt:
            continue
        q_unique = set(qt)

        # Считаем длину документов и DF по заголовкам выдачи
        df_counts: Dict[int, int] = {}
        total_len = 0
        doc_tfs: List[Dict[int, int]] = []
        doc_lens: List[int] = []

        for r in range(start, end):
            tt = t_toks_int[int(t_ids[r])]
            dl = len(tt)
            doc_lens.append(dl)
            total_len += dl
            tf: Dict[int, int] = {}
            for tok in tt:
                if tok in q_unique:
                    tf[tok] = tf.get(tok, 0) + 1
            for tok in tf:
                df_counts[tok] = df_counts.get(tok, 0) + 1
            doc_tfs.append(tf)

        avgdl = total_len / N if total_len > 0 else 1.0
        # Сглаженный положительный IDF внутри выдачи
        idfs = {
            tok: np.log((N - df + 0.5) / (df + 0.5) + 1.0)
            for tok, df in df_counts.items()
        }

        for offset in range(N):
            tf = doc_tfs[offset]
            if not tf:
                continue
            dl = doc_lens[offset]
            norm_len = 1.0 - b + b * (dl / avgdl)
            score = 0.0
            for tok, freq in tf.items():
                score += idfs[tok] * (freq * (k1 + 1.0)) / (freq + k1 * norm_len)
            bm25_scores[start + offset] = score

    return bm25_scores


def build_group_c_text_rich(
    df_train_text: pd.DataFrame,
    df_test_text: pd.DataFrame,
    force: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Группа C: богатые текстовые признаки query <-> title + within-search BM25 + ранги внутри выдачи.

    Зачем:
    - Лечит слабые места предыдущих ноутбуков (TF-IDF/RuBERT штрафовали длину и путали бренды/цифры).
    - Within-search BM25 автоматически занижает вес частого слова категории в выдаче и выделяет редкие слова модели/бренда.
    - Числовые токены (модель, размер, объём памяти) и нечёткий поиск по транслитерированным токенам
      ловят точные совпадения и пары вроде «айфон» <-> «iphone».
    """
    tr_cache = CACHE_DIR / "group_c_train.parquet"
    te_cache = CACHE_DIR / "group_c_test.parquet"
    if tr_cache.exists() and te_cache.exists() and not force:
        return pd.read_parquet(tr_cache), pd.read_parquet(te_cache)

    n_tr = len(df_train_text)
    all_q = pd.concat([df_train_text["query"], df_test_text["query"]], ignore_index=True)
    all_t = pd.concat([df_train_text["title"], df_test_text["title"]], ignore_index=True)

    # Индексируем уникальные запросы и заголовки
    q_codes, q_uniques = pd.factorize(all_q, sort=False)
    t_codes, t_uniques = pd.factorize(all_t, sort=False)

    q_cleaned, q_raw, q_lem, q_tr, q_nums = _tokenize_and_prepare(list(q_uniques))
    t_cleaned, t_raw, t_lem, t_tr, t_nums = _tokenize_and_prepare(list(t_uniques))

    # Уникальные пары (q_code, t_code)
    pairs = np.column_stack([q_codes, t_codes])
    pair_df = pd.DataFrame({"q": q_codes, "t": t_codes})
    pair_codes, uniq_pairs_idx = pd.factorize(
        pd.Series(q_codes.astype(np.int64) * 10_000_000 + t_codes.astype(np.int64)),
        sort=False,
    )
    first_occ = pair_df.drop_duplicates().to_numpy(dtype=np.int32)
    # Гарантируем порядок как у factorize
    assert len(first_occ) == len(uniq_pairs_idx)

    # Параллельный расчёт парных признаков на уникальных парах
    n_pairs = len(first_occ)
    chunks = np.array_split(first_occ, min(N_THREADS * 4, max(1, n_pairs // 10000)))
    worker_data = (q_cleaned, t_cleaned, q_raw, t_raw, q_lem, t_lem, q_tr, t_tr, q_nums, t_nums)

    with ProcessPoolExecutor(max_workers=N_THREADS, initializer=_init_pair_worker, initargs=(worker_data,)) as ex:
        mats = list(ex.map(_compute_pair_chunk, chunks))
    uniq_mat = np.vstack(mats)
    full_pair_mat = uniq_mat[pair_codes]

    # Целочисленные токены для быстрого within-search BM25
    lem_vocab: Dict[str, int] = {}
    def _to_ids(tok_lists):
        res = []
        for toks in tok_lists:
            ids = []
            for w in toks:
                if w not in lem_vocab:
                    lem_vocab[w] = len(lem_vocab)
                ids.append(lem_vocab[w])
            res.append(tuple(ids))
        return res

    q_lem_ids = _to_ids(q_lem)
    t_lem_ids = _to_ids(t_lem)

    raw_vocab: Dict[str, int] = {}
    def _to_raw_ids(tok_lists):
        res = []
        for toks in tok_lists:
            ids = []
            for w in toks:
                if w not in raw_vocab:
                    raw_vocab[w] = len(raw_vocab)
                ids.append(raw_vocab[w])
            res.append(tuple(ids))
        return res

    q_raw_ids = _to_raw_ids(q_raw)
    t_raw_ids = _to_raw_ids(t_raw)

    bm25_lem_tr = _compute_within_search_bm25(
        df_train_text["search_id"].to_numpy(), q_codes[:n_tr], t_codes[:n_tr], q_lem_ids, t_lem_ids
    )
    bm25_raw_tr = _compute_within_search_bm25(
        df_train_text["search_id"].to_numpy(), q_codes[:n_tr], t_codes[:n_tr], q_raw_ids, t_raw_ids
    )
    bm25_lem_te = _compute_within_search_bm25(
        df_test_text["search_id"].to_numpy(), q_codes[n_tr:], t_codes[n_tr:], q_lem_ids, t_lem_ids
    )
    bm25_raw_te = _compute_within_search_bm25(
        df_test_text["search_id"].to_numpy(), q_codes[n_tr:], t_codes[n_tr:], q_raw_ids, t_raw_ids
    )

    def _finish_split(search_ids_np: np.ndarray, pair_slice: np.ndarray, bm25_l: np.ndarray, bm25_r: np.ndarray) -> pd.DataFrame:
        pdf = pd.DataFrame(pair_slice, columns=_TEXT_PAIR_COLS)
        pdf["bm25_ws"] = bm25_l
        pdf["bm25_ws_raw"] = bm25_r

        # Внутривыдачные относительные текстовые признаки через Polars
        pl_t = pl.DataFrame({
            "search_id": search_ids_np,
            "bm25_ws": pdf["bm25_ws"].to_numpy(),
            "lem_query_recall": pdf["lem_query_recall"].to_numpy(),
            "lem_title_precision": pdf["lem_title_precision"].to_numpy(),
            "fuzz_token_set_ratio": pdf["fuzz_token_set_ratio"].to_numpy(),
            "fuzzy_tok_mean": pdf["fuzzy_tok_mean"].to_numpy(),
            "t_len": pdf["t_len"].to_numpy(),
        })
        ws_exprs = []
        for c in ["bm25_ws", "lem_query_recall", "lem_title_precision", "fuzz_token_set_ratio", "fuzzy_tok_mean"]:
            ws_exprs.extend(_ws_rel_exprs(c, ascending=False))
            ws_exprs.append((pl.col(c) - pl.col(c).max().over("search_id")).cast(pl.Float32).alias(f"{c}_diff_max"))
        ws_exprs.extend(_ws_rel_exprs("t_len", ascending=True))
        ws_pd = pl_t.select(ws_exprs).to_pandas()
        return pd.concat([pdf, ws_pd], axis=1)

    tr_df = _finish_split(df_train_text["search_id"].to_numpy(), full_pair_mat[:n_tr], bm25_lem_tr, bm25_raw_tr)
    te_df = _finish_split(df_test_text["search_id"].to_numpy(), full_pair_mat[n_tr:], bm25_lem_te, bm25_raw_te)

    tr_df.to_parquet(tr_cache, index=False)
    te_df.to_parquet(te_cache, index=False)
    return tr_df, te_df


# ==============================================================================
# Группа D: domain_market — рыночные цены/возраст/pctr по категории и локации (строго внутри фолда)
# ==============================================================================

def build_group_d_domain_market_fold(
    train_fold: pd.DataFrame,
    val_fold: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Группа D: рыночное положение цены, возраста и pctr в категории и (категория, локация).

    Вычисляется строго по train_fold без участия валидационного фолда!
    Зачем:
    - Абсолютная цена 5000 руб. дёшева для ноутбука и дорога для чехла.
    - Отношение к медиане/квартилям категории и (категория, локация) показывает выгодность предложения,
      что особенно важно для контакта (target=3).
    """
    pos = train_fold.loc[train_fold["price"] > 0]
    cat_price = pos.groupby("category")["log1p_price"].agg(
        cat_lp_med="median",
        cat_lp_mean="mean",
        cat_lp_std="std",
        cat_lp_q25=lambda s: np.quantile(s, 0.25),
        cat_lp_q75=lambda s: np.quantile(s, 0.75),
    ).reset_index()
    cat_price["cat_lp_std"] = cat_price["cat_lp_std"].fillna(1.0).clip(lower=0.1)

    # Empirical Bayes сглаженная медиана цены по (category, location_id)
    cl_price = pos.groupby(["category", "location_id"])["log1p_price"].agg(
        cl_lp_med="median", cl_n="count"
    ).reset_index().merge(cat_price[["category", "cat_lp_med"]], on="category", how="left")
    m_prior = 20.0
    cl_price["cl_lp_smooth"] = (
        (cl_price["cl_n"] * cl_price["cl_lp_med"] + m_prior * cl_price["cat_lp_med"])
        / (cl_price["cl_n"] + m_prior)
    )

    cat_other = train_fold.groupby("category").agg(
        cat_age_med=("log1p_item_age", "median"),
        cat_age_std=("log1p_item_age", "std"),
        cat_pctr_mean=("pctr", "mean"),
        cat_pctr_std=("pctr", "std"),
    ).reset_index()
    cat_other["cat_age_std"] = cat_other["cat_age_std"].fillna(1.0).clip(lower=0.1)
    cat_other["cat_pctr_std"] = cat_other["cat_pctr_std"].fillna(0.05).clip(lower=0.01)

    global_lp_med = float(pos["log1p_price"].median())
    global_age_med = float(train_fold["log1p_item_age"].median())
    global_pctr_mean = float(train_fold["pctr"].mean())

    def _transform(part: pd.DataFrame) -> pd.DataFrame:
        m = part[["search_id", "category", "location_id", "log1p_price", "log1p_item_age", "pctr", "user_logcat_median_view_price_7d"]].merge(
            cat_price, on="category", how="left"
        ).merge(
            cl_price[["category", "location_id", "cl_lp_smooth"]], on=["category", "location_id"], how="left"
        ).merge(
            cat_other, on="category", how="left"
        )
        m["cat_lp_med"] = m["cat_lp_med"].fillna(global_lp_med)
        m["cat_lp_std"] = m["cat_lp_std"].fillna(1.0)
        m["cat_lp_q25"] = m["cat_lp_q25"].fillna(global_lp_med - 0.5)
        m["cat_lp_q75"] = m["cat_lp_q75"].fillna(global_lp_med + 0.5)
        m["cl_lp_smooth"] = m["cl_lp_smooth"].fillna(m["cat_lp_med"])
        m["cat_age_med"] = m["cat_age_med"].fillna(global_age_med)
        m["cat_age_std"] = m["cat_age_std"].fillna(1.0)
        m["cat_pctr_mean"] = m["cat_pctr_mean"].fillna(global_pctr_mean)
        m["cat_pctr_std"] = m["cat_pctr_std"].fillna(0.05)

        out = pd.DataFrame(index=part.index)
        out["price_vs_cat_med"] = (m["log1p_price"] - m["cat_lp_med"]).to_numpy(dtype=np.float32)
        out["price_cat_zscore"] = ((m["log1p_price"] - m["cat_lp_mean"].fillna(m["cat_lp_med"])) / m["cat_lp_std"]).to_numpy(dtype=np.float32)
        out["price_vs_cat_q25"] = (m["log1p_price"] - m["cat_lp_q25"]).to_numpy(dtype=np.float32)
        out["price_vs_cat_q75"] = (m["log1p_price"] - m["cat_lp_q75"]).to_numpy(dtype=np.float32)
        out["price_vs_cat_loc_med"] = (m["log1p_price"] - m["cl_lp_smooth"]).to_numpy(dtype=np.float32)
        out["age_vs_cat_med"] = (m["log1p_item_age"] - m["cat_age_med"]).to_numpy(dtype=np.float32)
        out["age_cat_zscore"] = ((m["log1p_item_age"] - m["cat_age_med"]) / m["cat_age_std"]).to_numpy(dtype=np.float32)
        out["pctr_vs_cat_mean"] = (m["pctr"] - m["cat_pctr_mean"]).to_numpy(dtype=np.float32)
        out["pctr_cat_zscore"] = ((m["pctr"] - m["cat_pctr_mean"]) / m["cat_pctr_std"]).to_numpy(dtype=np.float32)

        u_lp = np.log1p(np.clip(m["user_logcat_median_view_price_7d"].to_numpy(dtype=np.float64), 0.0, None))
        out["user_med_price_vs_cat_med"] = (u_lp - m["cat_lp_med"].to_numpy(dtype=np.float64)).astype(np.float32)

        # Внутривыдачные ранги по рыночной цене
        pl_d = pl.DataFrame({
            "search_id": m["search_id"].to_numpy(),
            "price_vs_cat_med": out["price_vs_cat_med"].to_numpy(),
            "price_vs_cat_loc_med": out["price_vs_cat_loc_med"].to_numpy(),
        })
        ranks = pl_d.select([
            *_ws_rel_exprs("price_vs_cat_med", ascending=True),
            *_ws_rel_exprs("price_vs_cat_loc_med", ascending=True),
        ]).to_pandas()
        for c in ranks.columns:
            out[c] = ranks[c].to_numpy(dtype=np.float32)
        return out

    return _transform(train_fold), _transform(val_fold), _transform(test_df)


# ==============================================================================
# Группа E: oof_text_linear — линейная OOF-модель по TF-IDF заголовка (строго внутри фолда)
# ==============================================================================

def build_group_e_oof_text(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    force: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Группа E: out-of-fold скор линейной модели (TF-IDF word+char по title) на событие target > 0.

    Зачем:
    - Деревья не видят конкретные слова в заголовке («срочно», «оригинал», «брак», «торг», бренды).
    - Линейная логистическая регрессия (SGD) на word 1-2 + char 3-5 граммах извлекает лексический сигнал,
      ортогональный табличным и overlap-признакам.
    """
    tr_cache = CACHE_DIR / "group_e_train.parquet"
    te_cache = CACHE_DIR / "group_e_test.parquet"
    if tr_cache.exists() and te_cache.exists() and not force:
        return pd.read_parquet(tr_cache), pd.read_parquet(te_cache)

    y_bin = (train_df["target"].to_numpy() > 0).astype(np.int8)
    days = train_df["day"].to_numpy()
    titles_tr = train_df["title"].fillna("").astype(str).str.lower()
    titles_te = test_df["title"].fillna("").astype(str).str.lower()

    vec_word = TfidfVectorizer(
        ngram_range=(1, 2), min_df=15, max_features=80_000, sublinear_tf=True, dtype=np.float32
    )
    vec_char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=30, max_features=80_000, sublinear_tf=True, dtype=np.float32
    )

    from scipy.sparse import hstack
    X_w_tr = vec_word.fit_transform(titles_tr)
    X_c_tr = vec_char.fit_transform(titles_tr)
    X_tr = hstack([X_w_tr, X_c_tr]).tocsr()

    X_w_te = vec_word.transform(titles_te)
    X_c_te = vec_char.transform(titles_te)
    X_te = hstack([X_w_te, X_c_te]).tocsr()

    oof_score = np.zeros(len(train_df), dtype=np.float32)
    test_score = np.zeros(len(test_df), dtype=np.float32)

    for val_day in range(5):
        val_mask = days == val_day
        tr_mask = ~val_mask
        clf = SGDClassifier(
            loss="log_loss",
            alpha=1e-5,
            max_iter=15,
            tol=1e-3,
            class_weight="balanced",
            random_state=SEED + val_day,
        )
        clf.fit(X_tr[tr_mask], y_bin[tr_mask])
        oof_score[val_mask] = clf.decision_function(X_tr[val_mask]).astype(np.float32)
        test_score += clf.decision_function(X_te).astype(np.float32) / 5.0

    def _add_ws(search_ids_np: np.ndarray, raw_s: np.ndarray) -> pd.DataFrame:
        pl_e = pl.DataFrame({"search_id": search_ids_np, "oof_title_tfidf": raw_s})
        ws = pl_e.select([
            pl.col("oof_title_tfidf").cast(pl.Float32),
            *_ws_rel_exprs("oof_title_tfidf", ascending=False),
            (pl.col("oof_title_tfidf") - pl.col("oof_title_tfidf").max().over("search_id")).cast(pl.Float32).alias("oof_title_tfidf_diff_max"),
        ]).to_pandas()
        return ws

    tr_out = _add_ws(train_df["search_id"].to_numpy(), oof_score)
    te_out = _add_ws(test_df["search_id"].to_numpy(), test_score)
    tr_out.to_parquet(tr_cache, index=False)
    te_out.to_parquet(te_cache, index=False)
    return tr_out, te_out

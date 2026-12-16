"""Запуск экспериментов 01–07: честная валидация LODO5, сравнение LTR-лоссов, отбор фичей и ансамбль v1."""
from __future__ import annotations

import argparse
import gc
import time
from typing import Dict, List, Optional, Tuple

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from scipy.optimize import minimize

from .config import (
    CAT_COLS,
    EXP_LOG,
    N_THREADS,
    OOF_DIR,
    PRED_DIR,
    RAW_FEATURE_COLS,
    SEED,
)
from .data import load_test, load_train
from .features import build_group_d_domain_market_fold
from .metrics import dcg10_per_search, evaluate_oof, paired_comparison
from .submit import make_submission


# ==============================================================================
# Утилиты логирования, загрузки фичей и быстрого NDCG
# ==============================================================================

def _init_exp_log():
    if not EXP_LOG.exists():
        EXP_LOG.write_text(
            "# Журнал экспериментов (Avito Search Ranking)\n\n"
            "Основная валидация: **5-fold Leave-One-Day-Out (LODO5)** на всех **31 292** активных выдачах (дни 0–4).\n"
            "Для сопоставимости с предыдущими ноутбуками также отдельно приводится метрика на **Дне 4** (6 397 выдач).\n\n",
            encoding="utf-8",
        )


def _auto_verdict(comp: Dict, d4_comp: Optional[Dict], base_name: str) -> str:
    d = comp["delta"]
    lo = comp["ci95_low"]
    hi = comp["ci95_high"]
    d4_str = f" (День 4: `{d4_comp['delta']:+.6f}`)" if d4_comp is not None else ""
    if lo > 0:
        return f"Статистически значимый рост относительно `{base_name}`: `{d:+.6f}`{d4_str}."
    if hi < 0:
        return f"Статистически значимое ухудшение относительно `{base_name}`: `{d:+.6f}`{d4_str}."
    if d > 0:
        return f"Небольшой плюс `{d:+.6f}`{d4_str} относительно `{base_name}` (95% ДИ включает 0)."
    return f"Без улучшения относительно `{base_name}`: `{d:+.6f}`{d4_str}."


def _log_experiment(
    exp_id: str,
    title: str,
    hypothesis: str,
    res: Dict,
    comp: Optional[Dict] = None,
    comp_base_name: str = "",
    d4_comp: Optional[Dict] = None,
    top_features: Optional[List[Tuple[str, float]]] = None,
    extra_notes: str = "",
    verdict: str = "auto",
):
    _init_exp_log()
    d4 = res["by_day"][4]
    days_str = " | ".join(f"d{d}={v:.6f}" for d, v in res["by_day"].items())
    if verdict == "auto" and comp is not None:
        verdict = _auto_verdict(comp, d4_comp, comp_base_name)

    lines = [
        f"## {exp_id}: {title}",
        f"- **Гипотеза / изменения:** {hypothesis}",
        f"- **LODO5 NDCG@10 (31 292 выдачи):** `{res['ndcg10']:.6f}` | **День 4:** `{d4:.6f}`",
        f"- **По дням:** {days_str}",
        f"- **Клики (n={res['n_click_only']:,}) / Контакты (n={res['n_contact']:,}):** "
        f"click=`{res['click_only_ndcg10']:.6f}`, contact=`{res['contact_ndcg10']:.6f}`",
    ]
    if comp is not None:
        lines.append(
            f"- **Парная разница LODO5 vs `{comp_base_name}`:** `{comp['delta']:+.6f}` ({comp['delta_pct']:+.2f}%), "
            f"95% ДИ `[{comp['ci95_low']:+.6f}, {comp['ci95_high']:+.6f}]` | "
            f"Лучше/Равно/Хуже: `{comp['n_better']}/{comp['n_same']}/{comp['n_worse']}` | "
            f"Δclick=`{comp['delta_click_only']:+.6f}`, Δcontact=`{comp['delta_contact']:+.6f}`"
        )
    if d4_comp is not None:
        lines.append(
            f"- **Парная разница День 4 vs `{comp_base_name}`:** `{d4_comp['delta']:+.6f}` ({d4_comp['delta_pct']:+.2f}%), "
            f"95% ДИ `[{d4_comp['ci95_low']:+.6f}, {d4_comp['ci95_high']:+.6f}]`"
        )
    if top_features:
        tf_str = ", ".join(f"`{k}` ({v:.1f})" for k, v in top_features[:10])
        lines.append(f"- **Топ-10 признаков:** {tf_str}")
    if extra_notes:
        lines.append(f"- **Детали:** {extra_notes}")
    if verdict:
        lines.append(f"- **Вывод:** {verdict}")
    lines.append("")

    with EXP_LOG.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def _load_cached_features(groups: List[str], split_name: str) -> pd.DataFrame:
    from .config import CACHE_DIR
    parts = [pd.read_parquet(CACHE_DIR / f"group_{g}_{split_name}.parquet") for g in groups]
    return pd.concat(parts, axis=1)


def _save_preds(name: str, train_meta: pd.DataFrame, oof: np.ndarray, test_meta: pd.DataFrame, test_pred: np.ndarray):
    oof_df = train_meta[["search_id", "item_id", "day", "target"]].copy()
    oof_df["score"] = oof.astype(np.float64)
    oof_df.to_parquet(OOF_DIR / f"{name}.parquet", index=False)

    pred_df = test_meta[["search_id", "item_id"]].copy()
    pred_df["score"] = test_pred.astype(np.float64)
    pred_df.to_parquet(PRED_DIR / f"{name}.parquet", index=False)


def _load_oof(name: str) -> np.ndarray:
    return pd.read_parquet(OOF_DIR / f"{name}.parquet", columns=["score"])["score"].to_numpy()


def _load_pred(name: str) -> np.ndarray:
    return pd.read_parquet(PRED_DIR / f"{name}.parquet", columns=["score"])["score"].to_numpy()


def _active_query_row_mask(df_meta: pd.DataFrame) -> np.ndarray:
    """Маска строк, относящихся к выдачам с хотя бы одним действием (max(target) > 0)."""
    s_max = df_meta.groupby("search_id", sort=False)["target"].transform("max").to_numpy()
    return s_max > 0


def _ws_zscore(search_ids: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Нормализация скоров внутри каждого search_id (z-score) для корректного блендинга ранжировщиков."""
    pl_df = pl.DataFrame({"search_id": search_ids, "s": scores.astype(np.float64)})
    res = pl_df.select(
        pl.when(pl.col("s").std(ddof=0).over("search_id") > 1e-9)
        .then((pl.col("s") - pl.col("s").mean().over("search_id")) / pl.col("s").std(ddof=0).over("search_id"))
        .otherwise(0.0)
    ).to_numpy()
    return res[:, 0].astype(np.float64)


# ==============================================================================
# Exp 01: Базовые ориентиры (pctr и CatBoost RMSE 150)
# ==============================================================================

def run_exp01(train_meta: pd.DataFrame, test_meta: pd.DataFrame):
    print("\n=== EXP 01: Benchmarks (pctr & CatBoost RMSE 150) ===")
    res_pctr = evaluate_oof(train_meta, "pctr")
    _save_preds("pctr", train_meta, train_meta["pctr"].to_numpy(), test_meta, test_meta["pctr"].to_numpy())
    _log_experiment(
        "Exp 01a", "Сортировка по исходному `pctr`",
        "Прямой бейзлайн без обучения — сортировка по убыванию `pctr`.",
        res_pctr,
        verdict="Точка отсчёта: LODO5=0.274857, День 4=0.263564.",
    )

    ga_tr = _load_cached_features(["a"], "train")[RAW_FEATURE_COLS]
    ga_te = _load_cached_features(["a"], "test")[RAW_FEATURE_COLS]
    days = train_meta["day"].to_numpy()
    y = train_meta["target"].to_numpy(dtype=np.float32)

    oof = np.zeros(len(train_meta), dtype=np.float64)
    test_pred = np.zeros(len(test_meta), dtype=np.float64)
    t0 = time.time()
    for val_day in range(5):
        val_m = days == val_day
        tr_m = ~val_m
        pool_tr = cb.Pool(ga_tr.loc[tr_m], y[tr_m], cat_features=CAT_COLS)
        model = cb.CatBoostRegressor(
            loss_function="RMSE", iterations=150, depth=6, learning_rate=0.1,
            random_seed=SEED, thread_count=N_THREADS, allow_writing_files=False, verbose=False,
        )
        model.fit(pool_tr)
        oof[val_m] = model.predict(ga_tr.loc[val_m])
        test_pred += model.predict(ga_te) / 5.0
        del pool_tr, model
        gc.collect()

    train_eval = train_meta.copy()
    train_eval["cb_rmse_150"] = oof
    res_cb = evaluate_oof(train_eval, "cb_rmse_150")
    comp = paired_comparison(train_eval, "pctr", "cb_rmse_150")
    d4_comp = paired_comparison(train_eval.loc[days == 4], "pctr", "cb_rmse_150")
    _save_preds("cb_rmse_150", train_meta, oof, test_meta, test_pred)
    _log_experiment(
        "Exp 01b", "CatBoost RMSE (150 деревьев, исходные 15 признаков)",
        "Воспроизведение бейзлайна из ноутбука 02 на полном LODO5.",
        res_cb, comp=comp, comp_base_name="pctr", d4_comp=d4_comp,
        extra_notes=f"Время LODO5: {time.time() - t0:.1f}s",
        verdict="Сильный рост относительно pctr, но модель тратит ёмкость на 98% нулей вместо порядка внутри выдачи.",
    )


# ==============================================================================
# Универсальный LODO5-раннер для LightGBM / CatBoost / XGBoost
# ==============================================================================

def _build_fold_frames(
    train_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    val_m: np.ndarray,
    tr_m: np.ndarray,
    val_eval_m: np.ndarray,
    active_mask: np.ndarray,
    use_group_d: bool,
    drop_cols: Optional[List[str]] = None,
):
    """Формирует признаки для одного фолда, при необходимости добавляя строго внутрифолдовую Group D."""
    if use_group_d:
        d_cols = ["category", "location_id", "price", "log1p_price", "log1p_item_age", "pctr"]
        d_tr_in = pd.concat([
            train_meta.loc[~val_m, ["search_id", "user_logcat_median_view_price_7d"]],
            X_tr.loc[~val_m, d_cols],
        ], axis=1)
        d_val_in = pd.concat([
            train_meta.loc[val_m, ["search_id", "user_logcat_median_view_price_7d"]],
            X_tr.loc[val_m, d_cols],
        ], axis=1)
        d_te_in = pd.concat([
            test_meta[["search_id", "user_logcat_median_view_price_7d"]],
            X_te[d_cols],
        ], axis=1)
        d_tr_full, d_val_full, d_te_full = build_group_d_domain_market_fold(d_tr_in, d_val_in, d_te_in)
        d_tr_sub = d_tr_full.loc[tr_m[~val_m]]
        X_f_tr = pd.concat([X_tr.loc[tr_m].reset_index(drop=True), d_tr_sub.reset_index(drop=True)], axis=1)
        X_f_val_all = pd.concat([X_tr.loc[val_m].reset_index(drop=True), d_val_full.reset_index(drop=True)], axis=1)
        X_f_val_act = X_f_val_all.loc[active_mask[val_m]].reset_index(drop=True)
        X_f_te = pd.concat([X_te.reset_index(drop=True), d_te_full.reset_index(drop=True)], axis=1)
    else:
        X_f_tr = X_tr.loc[tr_m].reset_index(drop=True)
        X_f_val_all = X_tr.loc[val_m].reset_index(drop=True)
        X_f_val_act = X_tr.loc[val_eval_m].reset_index(drop=True)
        X_f_te = X_te

    if drop_cols:
        to_drop = [c for c in drop_cols if c in X_f_tr.columns]
        if to_drop:
            X_f_tr = X_f_tr.drop(columns=to_drop)
            X_f_val_all = X_f_val_all.drop(columns=to_drop)
            X_f_val_act = X_f_val_act.drop(columns=to_drop)
            X_f_te = X_f_te.drop(columns=to_drop)
    return X_f_tr, X_f_val_all, X_f_val_act, X_f_te


def _run_lgb_lodo5(
    exp_name: str,
    train_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    active_mask: np.ndarray,
    use_group_d: bool = False,
    objective: str = "lambdarank",
    params: Optional[Dict] = None,
    active_only_train: bool = True,
    val_days_only: Optional[List[int]] = None,
    day_weights: Optional[Dict[int, float]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[str, float]], List[int]]:
    days = train_meta["day"].to_numpy()
    y = train_meta["target"].to_numpy(dtype=np.int32)
    sids_tr = train_meta["search_id"].to_numpy()

    default_params = dict(
        objective=objective,
        metric="ndcg",
        ndcg_eval_at=[10],
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=10.0,
        cat_smooth=100.0,
        cat_l2=50.0,
        min_data_per_group=200,
        n_estimators=2500,
        random_state=SEED,
        n_jobs=N_THREADS,
        verbose=-1,
    )
    if objective == "lambdarank":
        default_params["label_gain"] = [0, 1, 2, 3]
        default_params["lambdarank_truncation_level"] = 30
    if params:
        default_params.update(params)

    oof = np.zeros(len(train_meta), dtype=np.float64)
    test_pred = np.zeros(len(test_meta), dtype=np.float64)
    best_iters: List[int] = []
    imp_sum = None
    feat_names = None

    folds = val_days_only if val_days_only is not None else list(range(5))
    for val_day in folds:
        val_m = days == val_day
        tr_m = (~val_m) & active_mask if active_only_train else (~val_m)
        val_eval_m = val_m & active_mask

        # Исключаем сырой location_id из LightGBM (константа внутри выдачи, 1332 уровня -> переобучение)
        X_f_tr, X_f_val_all, X_f_val_act, X_f_te = _build_fold_frames(
            train_meta, test_meta, X_tr, X_te, val_m, tr_m, val_eval_m, active_mask,
            use_group_d=use_group_d, drop_cols=["location_id"],
        )

        feat_names = list(X_f_tr.columns)
        g_tr = pd.Series(sids_tr[tr_m]).groupby(sids_tr[tr_m], sort=False).size().to_numpy()
        g_val = pd.Series(sids_tr[val_eval_m]).groupby(sids_tr[val_eval_m], sort=False).size().to_numpy()

        model = lgb.LGBMRanker(**default_params)
        cat_cols = [c for c in ["category"] if c in feat_names]
        w_tr = (
            np.array([day_weights.get(int(d), 1.0) for d in days[tr_m]], dtype=np.float32)
            if day_weights is not None
            else None
        )
        model.fit(
            X_f_tr, y[tr_m], group=g_tr, sample_weight=w_tr,
            eval_set=[(X_f_val_act, y[val_eval_m])], eval_group=[g_val],
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
        )
        best_iters.append(int(model.best_iteration_))
        oof[val_m] = model.predict(X_f_val_all)
        test_pred += model.predict(X_f_te) / len(folds)

        imp = model.booster_.feature_importance(importance_type="gain")
        imp_sum = imp if imp_sum is None else imp_sum + imp
        print(f"  [{exp_name}] Fold day={val_day}: best_iter={model.best_iteration_}, val_ndcg@10={model.best_score_['valid_0']['ndcg@10']:.6f}")

        del model, X_f_tr, X_f_val_all, X_f_val_act
        if use_group_d:
            del X_f_te
        gc.collect()

    imp_norm = 100.0 * imp_sum / (imp_sum.sum() + 1e-9)
    top_feats = sorted(zip(feat_names, imp_norm.tolist()), key=lambda x: -x[1])
    return oof, test_pred, top_feats, best_iters


def _run_cb_lodo5(
    exp_name: str,
    loss_function: str,
    train_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    active_mask: np.ndarray,
    use_group_d: bool = False,
    text_df_tr: Optional[pd.DataFrame] = None,
    text_df_te: Optional[pd.DataFrame] = None,
    iterations: int = 2000,
    depth: int = 6,
    learning_rate: float = 0.08,
    val_days_only: Optional[List[int]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[str, float]], List[int]]:
    days = train_meta["day"].to_numpy()
    y = train_meta["target"].to_numpy(dtype=np.float32)
    qid_tr_all = pd.factorize(train_meta["search_id"], sort=False)[0]
    qid_te_all = pd.factorize(test_meta["search_id"], sort=False)[0]

    oof = np.zeros(len(train_meta), dtype=np.float64)
    test_pred = np.zeros(len(test_meta), dtype=np.float64)
    best_iters: List[int] = []
    imp_sum = None
    feat_names = None

    folds = val_days_only if val_days_only is not None else list(range(5))
    for val_day in folds:
        val_m = days == val_day
        tr_m = (~val_m) & active_mask
        val_eval_m = val_m & active_mask

        X_f_tr, X_f_val_all, X_f_val_act, X_f_te = _build_fold_frames(
            train_meta, test_meta, X_tr, X_te, val_m, tr_m, val_eval_m, active_mask,
            use_group_d=use_group_d, drop_cols=None,
        )

        tcols: List[str] = []
        if text_df_tr is not None and text_df_te is not None:
            tcols = list(text_df_tr.columns)
            X_f_tr = pd.concat([X_f_tr, text_df_tr.loc[tr_m].reset_index(drop=True)], axis=1)
            X_f_val_all = pd.concat([X_f_val_all, text_df_tr.loc[val_m].reset_index(drop=True)], axis=1)
            X_f_val_act = pd.concat([X_f_val_act, text_df_tr.loc[val_eval_m].reset_index(drop=True)], axis=1)
            X_f_te = pd.concat([X_f_te.reset_index(drop=True), text_df_te.reset_index(drop=True)], axis=1)

        feat_names = list(X_f_tr.columns)
        cat_cols = [c for c in CAT_COLS if c in feat_names]

        pool_tr = cb.Pool(X_f_tr, y[tr_m], group_id=qid_tr_all[tr_m], cat_features=cat_cols, text_features=tcols or None)
        pool_val = cb.Pool(X_f_val_act, y[val_eval_m], group_id=qid_tr_all[val_eval_m], cat_features=cat_cols, text_features=tcols or None)

        model = cb.CatBoostRanker(
            loss_function=loss_function,
            eval_metric="NDCG:top=10;type=Base",
            iterations=iterations,
            depth=depth,
            learning_rate=learning_rate,
            early_stopping_rounds=100,
            random_seed=SEED + val_day,
            thread_count=N_THREADS,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(pool_tr, eval_set=pool_val, use_best_model=True)
        bi = int(model.get_best_iteration())
        best_iters.append(bi)
        oof[val_m] = model.predict(cb.Pool(X_f_val_all, group_id=qid_tr_all[val_m], cat_features=cat_cols, text_features=tcols or None))
        test_pred += model.predict(cb.Pool(X_f_te, group_id=qid_te_all, cat_features=cat_cols, text_features=tcols or None)) / len(folds)

        imp = model.get_feature_importance(pool_val)
        imp_sum = imp if imp_sum is None else imp_sum + imp

        evals = model.get_evals_result()
        val_hist = evals.get("validation", {}).get("NDCG:top=10;type=Base", [])
        best_val = val_hist[bi] if val_hist and 0 <= bi < len(val_hist) else float("nan")
        print(f"  [{exp_name}] Fold day={val_day}: best_iter={bi}, best_val={best_val:.6f}")

        del model, pool_tr, pool_val, X_f_tr, X_f_val_all, X_f_val_act
        if use_group_d or text_df_tr is not None:
            del X_f_te
        gc.collect()

    imp_norm = 100.0 * imp_sum / (imp_sum.sum() + 1e-9)
    top_feats = sorted(zip(feat_names, imp_norm.tolist()), key=lambda x: -x[1])
    return oof, test_pred, top_feats, best_iters


def _run_xgb_lodo5(
    exp_name: str,
    train_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    active_mask: np.ndarray,
    use_group_d: bool = False,
    params: Optional[Dict] = None,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[str, float]], List[int]]:
    days = train_meta["day"].to_numpy()
    y = train_meta["target"].to_numpy(dtype=np.float32)
    qid_tr_all = pd.factorize(train_meta["search_id"], sort=False)[0]

    default_params = dict(
        objective="rank:ndcg",
        ndcg_exp_gain=False,
        eval_metric="ndcg@10",
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=50,
        reg_alpha=1.0,
        reg_lambda=10.0,
        n_estimators=2000,
        early_stopping_rounds=100,
        tree_method="hist",
        random_state=SEED,
        n_jobs=N_THREADS,
    )
    if params:
        default_params.update(params)

    oof = np.zeros(len(train_meta), dtype=np.float64)
    test_pred = np.zeros(len(test_meta), dtype=np.float64)
    best_iters: List[int] = []
    imp_sum = None
    feat_names = None

    for val_day in range(5):
        val_m = days == val_day
        tr_m = (~val_m) & active_mask
        val_eval_m = val_m & active_mask

        X_f_tr, X_f_val_all, X_f_val_act, X_f_te = _build_fold_frames(
            train_meta, test_meta, X_tr, X_te, val_m, tr_m, val_eval_m, active_mask,
            use_group_d=use_group_d, drop_cols=["location_id"],
        )

        feat_names = list(X_f_tr.columns)
        model = xgb.XGBRanker(**default_params)
        model.fit(
            X_f_tr, y[tr_m], qid=qid_tr_all[tr_m],
            eval_set=[(X_f_val_act, y[val_eval_m])], eval_qid=[qid_tr_all[val_eval_m]],
            verbose=False,
        )
        bi = int(model.best_iteration)
        best_iters.append(bi)
        oof[val_m] = model.predict(X_f_val_all)
        test_pred += model.predict(X_f_te) / 5.0

        imp = model.feature_importances_
        imp_sum = imp if imp_sum is None else imp_sum + imp
        print(f"  [{exp_name}] Fold day={val_day}: best_iter={bi}, best_val={model.best_score:.6f}")

        del model, X_f_tr, X_f_val_all, X_f_val_act
        if use_group_d:
            del X_f_te
        gc.collect()

    imp_norm = 100.0 * imp_sum / (imp_sum.sum() + 1e-9)
    top_feats = sorted(zip(feat_names, imp_norm.tolist()), key=lambda x: -x[1])
    return oof, test_pred, top_feats, best_iters


def _eval_and_record(
    exp_id: str,
    title: str,
    hypothesis: str,
    name: str,
    base_name: str,
    train_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    oof: np.ndarray,
    test_pred: np.ndarray,
    top_feats: List[Tuple[str, float]],
    extra_notes: str,
    verdict: str = "auto",
) -> Dict:
    df_ev = train_meta.copy()
    df_ev[name] = oof
    df_ev[base_name] = _load_oof(base_name)
    res = evaluate_oof(df_ev, name)
    comp = paired_comparison(df_ev, base_name, name)
    d4_comp = paired_comparison(df_ev.loc[df_ev["day"] == 4], base_name, name)
    _save_preds(name, train_meta, oof, test_meta, test_pred)
    _log_experiment(
        exp_id, title, hypothesis, res,
        comp=comp, comp_base_name=base_name, d4_comp=d4_comp,
        top_features=top_feats, extra_notes=extra_notes, verdict=verdict,
    )
    return res


# ==============================================================================
# Exp 02..07
# ==============================================================================

def run_exp02(train_meta: pd.DataFrame, test_meta: pd.DataFrame, active_mask: np.ndarray) -> Tuple[str, str]:
    print("\n=== EXP 02: LTR Loss Comparison on Group A (raw_clean) ===")
    X_tr = _load_cached_features(["a"], "train")
    X_te = _load_cached_features(["a"], "test")

    # 1. LightGBM LambdaRank без сырого location_id
    t0 = time.time()
    oof_lmb, te_lmb, tf_lmb, bi_lmb = _run_lgb_lodo5(
        "lgb_lambdarank_A_clean", train_meta, test_meta, X_tr, X_te, active_mask,
        objective="lambdarank",
    )
    res_lmb = _eval_and_record(
        "Exp 02a-fix", "LightGBM LambdaRank (Group A, без сырого location_id, trunc=30)",
        "Убираем константный внутри выдачи location_id, расширяем truncation_level=30 и усиливаем регуляризацию категорий.",
        "lgb_lambdarank_A_clean", "cb_rmse_150", train_meta, test_meta, oof_lmb, te_lmb, tf_lmb,
        extra_notes=f"Время={time.time() - t0:.1f}s, best_iters={bi_lmb}",
    )

    # 2. LightGBM rank_xendcg без сырого location_id
    t0 = time.time()
    oof_xe, te_xe, tf_xe, bi_xe = _run_lgb_lodo5(
        "lgb_xendcg_A", train_meta, test_meta, X_tr, X_te, active_mask,
        objective="rank_xendcg",
    )
    res_xe = _eval_and_record(
        "Exp 02b", "LightGBM rank_xendcg (Group A, без сырого location_id)",
        "Сравнение гладкого listwise rank_xendcg против lambdarank на Group A.",
        "lgb_xendcg_A", "lgb_lambdarank_A_clean", train_meta, test_meta, oof_xe, te_xe, tf_xe,
        extra_notes=f"Время={time.time() - t0:.1f}s, best_iters={bi_xe}",
    )

    if res_xe["ndcg10"] >= res_lmb["ndcg10"]:
        best_lgb_obj, best_lgb_name, best_lgb_score = "rank_xendcg", "lgb_xendcg_A", res_xe["ndcg10"]
    else:
        best_lgb_obj, best_lgb_name, best_lgb_score = "lambdarank", "lgb_lambdarank_A_clean", res_lmb["ndcg10"]

    # Проверка стоп-условия: оба LightGBM уступили cb_rmse_150
    if best_lgb_score < 0.279303:
        print(f"WARNING: Best LightGBM on Group A ({best_lgb_name}={best_lgb_score:.6f}) < cb_rmse_150 (0.279303)!")

    # 3. CatBoost YetiRank
    t0 = time.time()
    oof_cb, te_cb, tf_cb, bi_cb = _run_cb_lodo5(
        "cb_yetirank_A", "YetiRank", train_meta, test_meta, X_tr, X_te, active_mask,
        iterations=2000, depth=6, learning_rate=0.08,
    )
    res_cb = _eval_and_record(
        "Exp 02c", "CatBoost YetiRank (Group A: raw_clean)",
        "Проверка CatBoost YetiRank (NDCG:top=10;type=Base) на Group A.",
        "cb_yetirank_A", best_lgb_name, train_meta, test_meta, oof_cb, te_cb, tf_cb,
        extra_notes=f"Время={time.time() - t0:.1f}s, best_iters={bi_cb}",
    )

    # 4. CatBoost QuerySoftMax
    t0 = time.time()
    oof_qsm, te_qsm, tf_qsm, bi_qsm = _run_cb_lodo5(
        "cb_querysoftmax_A", "QuerySoftMax", train_meta, test_meta, X_tr, X_te, active_mask,
        iterations=2000, depth=6, learning_rate=0.08,
    )
    _eval_and_record(
        "Exp 02d", "CatBoost QuerySoftMax (Group A: raw_clean)",
        "Проверка CatBoost QuerySoftMax (listwise softmax внутри выдачи) на Group A.",
        "cb_querysoftmax_A", best_lgb_name, train_meta, test_meta, oof_qsm, te_qsm, tf_qsm,
        extra_notes=f"Время={time.time() - t0:.1f}s, best_iters={bi_qsm}",
    )

    # 5. XGBoost rank:ndcg
    t0 = time.time()
    oof_xgb, te_xgb, tf_xgb, bi_xgb = _run_xgb_lodo5(
        "xgb_ndcg_A", train_meta, test_meta, X_tr, X_te, active_mask,
    )
    _eval_and_record(
        "Exp 02e", "XGBoost rank:ndcg (ndcg_exp_gain=False, Group A, без location_id)",
        "Проверка XGBoost rank:ndcg с линейным gain на Group A.",
        "xgb_ndcg_A", best_lgb_name, train_meta, test_meta, oof_xgb, te_xgb, tf_xgb,
        extra_notes=f"Время={time.time() - t0:.1f}s, best_iters={bi_xgb}",
    )

    print(f"Победитель LightGBM на Group A: objective={best_lgb_obj} ({best_lgb_name}, LODO5={best_lgb_score:.6f})")
    return best_lgb_obj, best_lgb_name


def run_exp03(train_meta: pd.DataFrame, test_meta: pd.DataFrame, active_mask: np.ndarray, lgb_obj: str, base_name: str):
    print(f"\n=== EXP 03: + Group B (within_search_core), obj={lgb_obj} ===")
    X_tr = _load_cached_features(["a", "b"], "train")
    X_te = _load_cached_features(["a", "b"], "test")
    t0 = time.time()
    oof, te, tf, bi = _run_lgb_lodo5("lgb_AB", train_meta, test_meta, X_tr, X_te, active_mask, objective=lgb_obj)
    return _eval_and_record(
        "Exp 03", f"LightGBM ({lgb_obj}) + Group B (внутривыдачные listwise признаки)",
        "Добавляем внутривыдачные ранги, z-score, доли и разрывы (pctr, цена, возраст, история) для инвариантности к сдвигу.",
        "lgb_AB", base_name, train_meta, test_meta, oof, te, tf,
        extra_notes=f"Признаков={X_tr.shape[1] - 1}, время={time.time() - t0:.1f}s, best_iters={bi}",
    )


def run_exp04(train_meta: pd.DataFrame, test_meta: pd.DataFrame, active_mask: np.ndarray, lgb_obj: str):
    print(f"\n=== EXP 04: + Group C (text_rich), obj={lgb_obj} ===")
    X_tr = _load_cached_features(["a", "b", "c"], "train")
    X_te = _load_cached_features(["a", "b", "c"], "test")
    t0 = time.time()
    oof, te, tf, bi = _run_lgb_lodo5("lgb_ABC", train_meta, test_meta, X_tr, X_te, active_mask, objective=lgb_obj)
    return _eval_and_record(
        "Exp 04", f"LightGBM ({lgb_obj}) + Group C (богатые текстовые признаки + within-search BM25)",
        "Добавляем within-search BM25, совпадения чисел/моделей, лемм, транслитерации, позиционность и fuzzy-метрики.",
        "lgb_ABC", "lgb_AB", train_meta, test_meta, oof, te, tf,
        extra_notes=f"Признаков={X_tr.shape[1] - 1}, время={time.time() - t0:.1f}s, best_iters={bi}",
    )


def run_exp05(train_meta: pd.DataFrame, test_meta: pd.DataFrame, active_mask: np.ndarray, lgb_obj: str):
    print(f"\n=== EXP 05: + Group D (domain_market, fold-internal), obj={lgb_obj} ===")
    X_tr = _load_cached_features(["a", "b", "c"], "train")
    X_te = _load_cached_features(["a", "b", "c"], "test")
    t0 = time.time()
    oof, te, tf, bi = _run_lgb_lodo5("lgb_ABCD", train_meta, test_meta, X_tr, X_te, active_mask, objective=lgb_obj, use_group_d=True)
    return _eval_and_record(
        "Exp 05", f"LightGBM ({lgb_obj}) + Group D (рыночные цены/возраст/pctr по категории и локации)",
        "Добавляем внутрифолдовые рыночные агрегаты (цена/возраст/pctr vs медиана категории и сглаженная локация).",
        "lgb_ABCD", "lgb_ABC", train_meta, test_meta, oof, te, tf,
        extra_notes=f"Время={time.time() - t0:.1f}s, best_iters={bi}",
    )


def run_exp06(train_meta: pd.DataFrame, test_meta: pd.DataFrame, active_mask: np.ndarray, lgb_obj: str, use_d: bool, best_prev_name: str):
    print(f"\n=== EXP 06: + Group E (oof_text_linear), obj={lgb_obj} ===")
    X_tr = _load_cached_features(["a", "b", "c", "e"], "train")
    X_te = _load_cached_features(["a", "b", "c", "e"], "test")
    t0 = time.time()
    oof, te, tf, bi = _run_lgb_lodo5("lgb_best_E", train_meta, test_meta, X_tr, X_te, active_mask, objective=lgb_obj, use_group_d=use_d)
    return _eval_and_record(
        "Exp 06", f"LightGBM ({lgb_obj}) + Group E (OOF линейный TF-IDF скор заголовка)",
        "Добавляем out-of-fold скор SGDClassifier (word 1-2 + char 3-5 по заголовку) и его внутривыдачные ранги.",
        "lgb_best_E", best_prev_name, train_meta, test_meta, oof, te, tf,
        extra_notes=f"use_group_d={use_d}, время={time.time() - t0:.1f}s, best_iters={bi}",
    )


def _optimize_blend_weights_nested(
    train_meta: pd.DataFrame,
    model_names: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Вложенная оптимизация весов внутривыдачно-нормированного бленда на LODO5 (без утечки)."""
    sids = train_meta["search_id"].to_numpy()
    days = train_meta["day"].to_numpy()

    z_oofs = {m: _ws_zscore(sids, _load_oof(m)) for m in model_names}
    te_sids = pd.read_parquet(PRED_DIR / f"{model_names[0]}.parquet", columns=["search_id"])["search_id"].to_numpy()
    z_tests = {m: _ws_zscore(te_sids, _load_pred(m)) for m in model_names}

    active_m = _active_query_row_mask(train_meta)
    act_df = train_meta.loc[active_m, ["search_id", "item_id", "day", "target"]].copy()
    for m in model_names:
        act_df[m] = z_oofs[m][active_m]

    ideal = dcg10_per_search(act_df, "target")
    ideal = ideal[ideal > 0]

    M = np.column_stack([act_df[m].to_numpy(dtype=np.float64) for m in model_names])
    act_days = act_df["day"].to_numpy()
    act_sids = act_df["search_id"].to_numpy()
    act_iids = act_df["item_id"].to_numpy()
    act_tgt = act_df["target"].to_numpy(dtype=np.float64)

    def _fast_ndcg(mask_rows: np.ndarray, w: np.ndarray) -> float:
        sub_s = act_sids[mask_rows]
        sub_i = act_iids[mask_rows]
        sub_t = act_tgt[mask_rows]
        sc = M[mask_rows] @ w
        order = np.lexsort((sub_i, -sc, sub_s))
        s_ord = sub_s[order]
        t_ord = sub_t[order]
        breaks = np.flatnonzero(np.r_[True, s_ord[1:] != s_ord[:-1], True])
        ndcgs = []
        for k in range(len(breaks) - 1):
            a, b = int(breaks[k]), int(breaks[k + 1])
            top_t = t_ord[a:min(a + 10, b)]
            dcg = float(np.sum(top_t / np.log2(np.arange(1, len(top_t) + 1) + 1.0)))
            ndcgs.append(dcg / float(ideal[s_ord[a]]))
        return float(np.mean(ndcgs))

    oof_blend = np.zeros(len(train_meta), dtype=np.float64)
    test_weights = []
    full_M = np.column_stack([z_oofs[m] for m in model_names])
    test_M = np.column_stack([z_tests[m] for m in model_names])

    for val_day in range(5):
        tr_rows = act_days != val_day
        best_w = np.ones(len(model_names)) / len(model_names)
        best_score = -1.0

        rng = np.random.default_rng(SEED + val_day)
        candidates = [np.eye(len(model_names))[i] for i in range(len(model_names))]
        candidates.append(np.ones(len(model_names)) / len(model_names))
        for _ in range(100):
            candidates.append(rng.dirichlet(np.ones(len(model_names))))

        for w in candidates:
            sc = _fast_ndcg(tr_rows, w)
            if sc > best_score:
                best_score = sc
                best_w = w

        def _obj(raw_w):
            w = np.maximum(raw_w, 0.0)
            if w.sum() <= 1e-9:
                return 0.0
            w = w / w.sum()
            return -_fast_ndcg(tr_rows, w)

        opt = minimize(_obj, best_w, method="Nelder-Mead", options={"maxiter": 60, "xatol": 1e-3})
        w_opt = np.maximum(opt.x, 0.0)
        w_opt = w_opt / w_opt.sum()
        print(f"  [Blend Fold day={val_day}] weights={np.round(w_opt, 3).tolist()}, train_ndcg={-_obj(w_opt):.6f}")

        val_mask_full = days == val_day
        oof_blend[val_mask_full] = full_M[val_mask_full] @ w_opt
        test_weights.append(w_opt)

    mean_w = np.mean(test_weights, axis=0)
    mean_w = mean_w / mean_w.sum()
    print(f"  [Blend] Средние веса для теста: {dict(zip(model_names, np.round(mean_w, 4).tolist()))}")
    test_blend = test_M @ mean_w
    return oof_blend, test_blend


def run_exp07(
    train_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    active_mask: np.ndarray,
    groups: List[str],
    use_d: bool,
    best_single_prev: str,
):
    print(f"\n=== EXP 07: Multi-family v1 on groups={groups}, use_d={use_d} ===")
    X_tr = _load_cached_features(groups, "train")
    X_te = _load_cached_features(groups, "test")

    tuned_lgb_params = dict(
        learning_rate=0.04,
        num_leaves=63,
        min_child_samples=100,
        colsample_bytree=0.7,
        subsample=0.8,
        reg_alpha=1.0,
        reg_lambda=10.0,
        n_estimators=3000,
    )

    # 1. LightGBM LambdaRank v1
    if not (OOF_DIR / "lgb_lambdarank_v1.parquet").exists():
        t0 = time.time()
        oof_lmb, te_lmb, tf_lmb, bi_lmb = _run_lgb_lodo5(
            "lgb_lambdarank_v1", train_meta, test_meta, X_tr, X_te, active_mask,
            use_group_d=use_d, objective="lambdarank", params=tuned_lgb_params,
        )
        _eval_and_record(
            "Exp 07a", "LightGBM LambdaRank v1 (тюнинг регуляризации на лучших признаках)",
            "Tuned LightGBM LambdaRank (lr=0.04, reg_lambda=10, colsample=0.7, без сырого location_id).",
            "lgb_lambdarank_v1", best_single_prev, train_meta, test_meta, oof_lmb, te_lmb, tf_lmb,
            extra_notes=f"Время={time.time() - t0:.1f}s, best_iters={bi_lmb}",
        )
    else:
        print("  [lgb_lambdarank_v1] Уже вычислен, пропускаем.")

    # 2. LightGBM rank_xendcg v1
    if not (OOF_DIR / "lgb_xendcg_v1.parquet").exists():
        t0 = time.time()
        oof_xe, te_xe, tf_xe, bi_xe = _run_lgb_lodo5(
            "lgb_xendcg_v1", train_meta, test_meta, X_tr, X_te, active_mask,
            use_group_d=use_d, objective="rank_xendcg", params=tuned_lgb_params,
        )
        _eval_and_record(
            "Exp 07b", "LightGBM rank_xendcg v1 (тюнинг регуляризации на лучших признаках)",
            "Tuned LightGBM rank_xendcg (гладкий listwise loss) на лучшем наборе признаков.",
            "lgb_xendcg_v1", best_single_prev, train_meta, test_meta, oof_xe, te_xe, tf_xe,
            extra_notes=f"Время={time.time() - t0:.1f}s, best_iters={bi_xe}",
        )
    else:
        print("  [lgb_xendcg_v1] Уже вычислен, пропускаем.")

    # 3. CatBoost YetiRank (сначала проба text_features на Дне 4 vs без text_features)
    if not (OOF_DIR / "cb_yetirank_v1.parquet").exists():
        text_tr_all = load_train(["query", "title"])
        text_te_all = load_test(["query", "title"])
        d4_ev = train_meta.loc[train_meta["day"] == 4].copy()

        t0 = time.time()
        oof_cb_notxt_d4, _, _, _ = _run_cb_lodo5(
            "cb_yeti_notxt_d4", "YetiRank", train_meta, test_meta, X_tr, X_te, active_mask,
            use_group_d=use_d, iterations=1200, depth=6, learning_rate=0.08, val_days_only=[4],
        )
        t_notxt_d4 = time.time() - t0
        d4_ev["cb_notxt"] = oof_cb_notxt_d4[train_meta["day"].to_numpy() == 4]
        ndcg_notxt_d4 = evaluate_oof(d4_ev, "cb_notxt")["ndcg10"]

        t0 = time.time()
        oof_cb_txt_d4, _, _, _ = _run_cb_lodo5(
            "cb_yeti_txt_d4", "YetiRank", train_meta, test_meta, X_tr, X_te, active_mask,
            use_group_d=use_d, text_df_tr=text_tr_all, text_df_te=text_te_all,
            iterations=1200, depth=6, learning_rate=0.08, val_days_only=[4],
        )
        t_txt_d4 = time.time() - t0
        d4_ev["cb_txt"] = oof_cb_txt_d4[train_meta["day"].to_numpy() == 4]
        ndcg_txt_d4 = evaluate_oof(d4_ev, "cb_txt")["ndcg10"]
        print(f"  [Probe CB YetiRank Day 4] no_text={ndcg_notxt_d4:.6f} ({t_notxt_d4:.1f}s) vs with_text={ndcg_txt_d4:.6f} ({t_txt_d4:.1f}s)")

        use_cb_text = (t_txt_d4 < 180.0) and (ndcg_txt_d4 > ndcg_notxt_d4 + 0.0002)
        t0 = time.time()
        oof_yeti, te_yeti, tf_yeti, bi_yeti = _run_cb_lodo5(
            "cb_yetirank_v1", "YetiRank", train_meta, test_meta, X_tr, X_te, active_mask,
            use_group_d=use_d,
            text_df_tr=text_tr_all if use_cb_text else None,
            text_df_te=text_te_all if use_cb_text else None,
            iterations=2000, depth=6, learning_rate=0.08,
        )
        _eval_and_record(
            "Exp 07c", f"CatBoost YetiRank v1 (text_features={use_cb_text})",
            "CatBoost YetiRank на лучшем наборе признаков; text_features включаем только если ускоряет и улучшает День 4.",
            "cb_yetirank_v1", best_single_prev, train_meta, test_meta, oof_yeti, te_yeti, tf_yeti,
            extra_notes=f"Время={time.time() - t0:.1f}s, best_iters={bi_yeti}, Day4_probe no_txt={ndcg_notxt_d4:.6f} vs txt={ndcg_txt_d4:.6f} ({t_txt_d4:.1f}s)",
        )
    else:
        print("  [cb_yetirank_v1] Уже вычислен, пропускаем.")

    # 4. CatBoost QuerySoftMax v1
    if not (OOF_DIR / "cb_querysoftmax_v1.parquet").exists():
        t0 = time.time()
        oof_qsm, te_qsm, tf_qsm, bi_qsm = _run_cb_lodo5(
            "cb_querysoftmax_v1", "QuerySoftMax", train_meta, test_meta, X_tr, X_te, active_mask,
            use_group_d=use_d, iterations=2000, depth=6, learning_rate=0.08,
        )
        _eval_and_record(
            "Exp 07d", "CatBoost QuerySoftMax v1",
            "CatBoost QuerySoftMax (listwise softmax внутри выдачи) на лучшем наборе признаков.",
            "cb_querysoftmax_v1", best_single_prev, train_meta, test_meta, oof_qsm, te_qsm, tf_qsm,
            extra_notes=f"Время={time.time() - t0:.1f}s, best_iters={bi_qsm}",
        )
    else:
        print("  [cb_querysoftmax_v1] Уже вычислен, пропускаем.")

    # 5. XGBoost rank:ndcg v1
    if not (OOF_DIR / "xgb_ndcg_v1.parquet").exists():
        t0 = time.time()
        oof_xgb, te_xgb, tf_xgb, bi_xgb = _run_xgb_lodo5(
            "xgb_ndcg_v1", train_meta, test_meta, X_tr, X_te, active_mask, use_group_d=use_d,
            params=dict(
                max_depth=6, learning_rate=0.04, min_child_weight=80,
                colsample_bytree=0.7, subsample=0.8, reg_alpha=1.0, reg_lambda=10.0, n_estimators=2500,
            ),
        )
        _eval_and_record(
            "Exp 07e", "XGBoost rank:ndcg v1 (ndcg_exp_gain=False, без location_id)",
            "XGBoost rank:ndcg с линейным gain и усиленной регуляризацией на лучшем наборе признаков.",
            "xgb_ndcg_v1", best_single_prev, train_meta, test_meta, oof_xgb, te_xgb, tf_xgb,
            extra_notes=f"Время={time.time() - t0:.1f}s, best_iters={bi_xgb}",
        )
    else:
        print("  [xgb_ndcg_v1] Уже вычислен, пропускаем.")

    # 6. Вложенный LODO5 бленд 5 моделей
    families = ["lgb_lambdarank_v1", "lgb_xendcg_v1", "cb_yetirank_v1", "cb_querysoftmax_v1", "xgb_ndcg_v1"]
    oof_means = {m: evaluate_oof(train_meta.assign(**{m: _load_oof(m)}), m)["ndcg10"] for m in families}
    best_single = max(oof_means, key=oof_means.get)

    oof_blend, test_blend = _optimize_blend_weights_nested(train_meta, families)
    _eval_and_record(
        "Exp 07f", "Ансамбль v1 (5 моделей, внутривыдачная z-нормализация, вложенный LODO5 подбор весов)",
        f"Смешиваем {families} после внутривыдачной z-нормализации. Веса каждого фолда подбираются строго на 4 других днях.",
        "blend_v1", best_single, train_meta, test_meta, oof_blend, test_blend, [],
        extra_notes=f"Лучшая одиночная модель: {best_single} ({oof_means[best_single]:.6f}); все={ {k: round(v, 6) for k, v in oof_means.items()} }",
    )

    # Калибровочный сабмит #1
    make_submission(test_meta, test_blend, "sub01_v1_blend")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-exp", type=int, default=1)
    parser.add_argument("--to-exp", type=int, default=7)
    parser.add_argument("--lgb-obj", type=str, default="auto")
    args = parser.parse_args()

    train_meta = load_train(["search_id", "item_id", "day", "pctr", "target", "user_logcat_median_view_price_7d"])
    test_meta = load_test(["search_id", "item_id", "day", "pctr", "user_logcat_median_view_price_7d"])
    active_mask = _active_query_row_mask(train_meta)
    print(f"Активных строк для LTR: {active_mask.sum():,} из {len(train_meta):,} ({100*active_mask.mean():.1f}%)")

    if args.from_exp <= 1 <= args.to_exp:
        run_exp01(train_meta, test_meta)

    lgb_obj = args.lgb_obj
    base_a_name = "lgb_lambdarank_A_clean"

    if args.from_exp <= 2 <= args.to_exp:
        lgb_obj, base_a_name = run_exp02(train_meta, test_meta, active_mask)
    elif lgb_obj == "auto":
        # Автоопределение из сохранённых OOF
        s_lmb = evaluate_oof(train_meta.assign(s=_load_oof("lgb_lambdarank_A_clean")), "s")["ndcg10"]
        s_xe = evaluate_oof(train_meta.assign(s=_load_oof("lgb_xendcg_A")), "s")["ndcg10"]
        if s_xe >= s_lmb:
            lgb_obj, base_a_name = "rank_xendcg", "lgb_xendcg_A"
        else:
            lgb_obj, base_a_name = "lambdarank", "lgb_lambdarank_A_clean"

    if args.from_exp <= 3 <= args.to_exp:
        run_exp03(train_meta, test_meta, active_mask, lgb_obj=lgb_obj, base_name=base_a_name)
    if args.from_exp <= 4 <= args.to_exp:
        run_exp04(train_meta, test_meta, active_mask, lgb_obj=lgb_obj)

    use_d = False
    best_prev = "lgb_ABC"
    if args.from_exp <= 5 <= args.to_exp:
        res_04 = evaluate_oof(train_meta.assign(s=_load_oof("lgb_ABC")), "s")
        res_05 = run_exp05(train_meta, test_meta, active_mask, lgb_obj=lgb_obj)
        if res_05["ndcg10"] > res_04["ndcg10"] + 0.0002 and (res_05["by_day"][4] - res_04["by_day"][4]) >= -0.003:
            use_d = True
            best_prev = "lgb_ABCD"
    elif (OOF_DIR / "lgb_ABCD.parquet").exists() and (OOF_DIR / "lgb_ABC.parquet").exists():
        res_04 = evaluate_oof(train_meta.assign(s=_load_oof("lgb_ABC")), "s")
        res_05 = evaluate_oof(train_meta.assign(s=_load_oof("lgb_ABCD")), "s")
        if res_05["ndcg10"] > res_04["ndcg10"] + 0.0002 and (res_05["by_day"][4] - res_04["by_day"][4]) >= -0.003:
            use_d = True
            best_prev = "lgb_ABCD"

    use_e = False
    if args.from_exp <= 6 <= args.to_exp:
        res_prev = evaluate_oof(train_meta.assign(s=_load_oof(best_prev)), "s")
        res_06 = run_exp06(train_meta, test_meta, active_mask, lgb_obj=lgb_obj, use_d=use_d, best_prev_name=best_prev)
        if res_06["ndcg10"] > res_prev["ndcg10"] + 0.0002 and (res_06["by_day"][4] - res_prev["by_day"][4]) >= -0.003:
            use_e = True
            best_prev = "lgb_best_E"
    elif (OOF_DIR / "lgb_best_E.parquet").exists():
        res_prev = evaluate_oof(train_meta.assign(s=_load_oof(best_prev)), "s")
        res_06 = evaluate_oof(train_meta.assign(s=_load_oof("lgb_best_E")), "s")
        if res_06["ndcg10"] > res_prev["ndcg10"] + 0.0002 and (res_06["by_day"][4] - res_prev["by_day"][4]) >= -0.003:
            use_e = True
            best_prev = "lgb_best_E"

    if args.from_exp <= 7 <= args.to_exp:
        groups = ["a", "b", "c"] + (["e"] if use_e else [])
        run_exp07(train_meta, test_meta, active_mask, groups=groups, use_d=use_d, best_single_prev=best_prev)


if __name__ == "__main__":
    main()

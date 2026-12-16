"""Exp 13: Полный ретрейн v3 Model Zoo на всех 5 днях (d0-d4) + мультисид + супер-ансамбль."""
from __future__ import annotations

import argparse
import gc
import json
import time
from typing import Dict, List

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from .config import CACHE_DIR, CAT_COLS, N_THREADS, OOF_DIR, PRED_DIR, SEED
from .data import load_test, load_train
from .exp10_f2plus import _build_sub02_zscore, _load_v3_features
from .features import build_group_d_domain_market_fold
from .submit import make_submission
from .train_eval import _active_query_row_mask, _ws_zscore


def _save_full5_pred(name: str, test_meta: pd.DataFrame, scores: np.ndarray):
    out = test_meta[["search_id", "item_id"]].copy()
    out["score"] = scores.astype(np.float64)
    out.to_parquet(PRED_DIR / f"full5_{name}.parquet", index=False)


def _infer_bayes_alpha() -> float:
    p_act = pd.read_parquet(OOF_DIR / "lgb_bin_action_v3_all.parquet", columns=["score"])["score"].to_numpy()
    p_cnt = pd.read_parquet(OOF_DIR / "lgb_bin_contact_v3_all.parquet", columns=["score"])["score"].to_numpy()
    p_bay = pd.read_parquet(OOF_DIR / "lgb_bayes_v3_all.parquet", columns=["score"])["score"].to_numpy()
    mask = p_cnt > 1e-6
    alpha = float(np.median((p_bay[mask] - p_act[mask]) / p_cnt[mask]))
    return float(np.clip(round(alpha * 2.0) / 2.0, 0.5, 5.0))


def _fit_lgb_ranker_full5(
    name: str,
    seeds: List[int],
    params: Dict,
    X_tr_act: pd.DataFrame,
    y_act: np.ndarray,
    g_act: np.ndarray,
    days_act: np.ndarray,
    X_te_nod: pd.DataFrame,
    test_meta: pd.DataFrame,
    day_weights: Dict[int, float] | None = None,
) -> np.ndarray:
    p_path = PRED_DIR / f"full5_{name}.parquet"
    if p_path.exists():
        print(f"[SKIP] full5_{name} already exists.")
        return pd.read_parquet(p_path, columns=["score"])["score"].to_numpy()

    t0 = time.time()
    w_tr = (
        np.array([day_weights.get(int(d), 1.0) for d in days_act], dtype=np.float32)
        if day_weights is not None
        else None
    )
    preds = np.zeros(len(X_te_nod), dtype=np.float64)
    cat_cols = [c for c in ["category"] if c in X_tr_act.columns]
    for sd in seeds:
        p = dict(params)
        p["random_state"] = sd
        model = lgb.LGBMRanker(**p)
        model.fit(X_tr_act, y_act, group=g_act, sample_weight=w_tr, categorical_feature=cat_cols)
        preds += model.predict(X_te_nod) / len(seeds)
        del model
        gc.collect()

    _save_full5_pred(name, test_meta, preds)
    print(f"  [full5_{name}] {len(seeds)} seeds done in {time.time()-t0:.1f}s")
    return preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bayes-alpha", type=float, default=None)
    args = parser.parse_args()

    t0 = time.time()
    weights_path = CACHE_DIR / "exp12_blend_weights.json"
    cfg = json.loads(weights_path.read_text(encoding="utf-8"))
    models_order: List[str] = cfg["models"]
    use_anchor_a: bool = bool(cfg["use_anchor_a"])
    w_a = np.array(cfg["w_slice_a"], dtype=np.float64)
    w_b = np.array(cfg["w_slice_b"], dtype=np.float64)
    bayes_alpha = args.bayes_alpha if args.bayes_alpha is not None else _infer_bayes_alpha()
    print(f"Loaded exp12 weights ({cfg['winner_name']}), use_anchor_a={use_anchor_a}, bayes_alpha={bayes_alpha}")

    meta_cols_tr = [
        "search_id", "item_id", "day", "pctr", "target",
        "query", "title", "user_logcat_median_view_price_7d",
    ]
    meta_cols_te = [
        "search_id", "item_id", "day", "pctr",
        "query", "title", "user_logcat_median_view_price_7d",
    ]
    train_meta = load_train(meta_cols_tr)
    test_meta = load_test(meta_cols_te)
    X_tr = _load_v3_features("train")
    X_te = _load_v3_features("test")

    # Group D строго на всех 5 днях d0-d4
    d_cols = ["category", "location_id", "price", "log1p_price", "log1p_item_age", "pctr"]
    d_tr_in = pd.concat([train_meta[["search_id", "user_logcat_median_view_price_7d"]], X_tr[d_cols]], axis=1)
    d_te_in = pd.concat([test_meta[["search_id", "user_logcat_median_view_price_7d"]], X_te[d_cols]], axis=1)
    d_tr_full, _, d_te_full = build_group_d_domain_market_fold(d_tr_in, d_tr_in.iloc[:10], d_te_in)
    del d_tr_in, d_te_in

    X_tr_all = pd.concat([X_tr.reset_index(drop=True), d_tr_full.reset_index(drop=True)], axis=1)
    X_te_all = pd.concat([X_te.reset_index(drop=True), d_te_full.reset_index(drop=True)], axis=1)
    del X_tr, X_te, d_tr_full, d_te_full
    gc.collect()

    active_mask = _active_query_row_mask(train_meta)
    days_all = train_meta["day"].to_numpy()
    y_all = train_meta["target"].to_numpy()
    sids_all = train_meta["search_id"].to_numpy()

    X_tr_nod = X_tr_all.drop(columns=["location_id"])
    X_te_nod = X_te_all.drop(columns=["location_id"])

    # Активный срез для LTR-моделей
    X_tr_act_nod = X_tr_nod.loc[active_mask].reset_index(drop=True)
    y_act_i32 = y_all[active_mask].astype(np.int32)
    y_act_f32 = y_all[active_mask].astype(np.float32)
    days_act = days_all[active_mask]
    sids_act = sids_all[active_mask]
    g_act = pd.Series(sids_act).groupby(sids_act, sort=False).size().to_numpy()
    qid_act = pd.factorize(sids_act, sort=False)[0]

    preds_full5: Dict[str, np.ndarray] = {}

    # 1. lgb_xendcg_v3_f2plus (1 seed)
    preds_full5["lgb_xendcg_v3_f2plus"] = _fit_lgb_ranker_full5(
        "lgb_xendcg_v3_f2plus",
        [SEED],
        dict(
            objective="rank_xendcg", learning_rate=0.04, num_leaves=63, min_child_samples=100,
            colsample_bytree=0.7, subsample=0.8, subsample_freq=1, reg_alpha=1.0, reg_lambda=10.0,
            cat_smooth=100.0, cat_l2=50.0, min_data_per_group=200, n_estimators=230, n_jobs=N_THREADS, verbose=-1,
        ),
        X_tr_act_nod, y_act_i32, g_act, days_act, X_te_nod, test_meta, day_weights=None,
    )

    # 2. lgb_xendcg_v3_f2plus_w34 (2 seeds)
    w34_map = {0: 1.0, 1: 1.0, 2: 1.0, 3: 3.0, 4: 3.0}
    preds_full5["lgb_xendcg_v3_f2plus_w34"] = _fit_lgb_ranker_full5(
        "lgb_xendcg_v3_f2plus_w34",
        [SEED, SEED + 201],
        dict(
            objective="rank_xendcg", learning_rate=0.04, num_leaves=63, min_child_samples=100,
            colsample_bytree=0.7, subsample=0.8, subsample_freq=1, reg_alpha=1.0, reg_lambda=10.0,
            cat_smooth=100.0, cat_l2=50.0, min_data_per_group=200, n_estimators=240, n_jobs=N_THREADS, verbose=-1,
        ),
        X_tr_act_nod, y_act_i32, g_act, days_act, X_te_nod, test_meta, day_weights=w34_map,
    )

    # 3. lgb_lambdarank_v3_w34 (1 seed)
    preds_full5["lgb_lambdarank_v3_w34"] = _fit_lgb_ranker_full5(
        "lgb_lambdarank_v3_w34",
        [SEED + 11],
        dict(
            objective="lambdarank", label_gain=[0, 1, 2, 3], lambdarank_truncation_level=30,
            learning_rate=0.04, num_leaves=63, min_child_samples=100,
            colsample_bytree=0.7, subsample=0.8, subsample_freq=1, reg_alpha=1.0, reg_lambda=10.0,
            cat_smooth=100.0, cat_l2=50.0, min_data_per_group=200, n_estimators=220, n_jobs=N_THREADS, verbose=-1,
        ),
        X_tr_act_nod, y_act_i32, g_act, days_act, X_te_nod, test_meta, day_weights=w34_map,
    )

    # 4. lgb_xendcg_v3_deep (1 seed)
    preds_full5["lgb_xendcg_v3_deep"] = _fit_lgb_ranker_full5(
        "lgb_xendcg_v3_deep",
        [SEED + 100],
        dict(
            objective="rank_xendcg", learning_rate=0.03, num_leaves=127, min_child_samples=150,
            colsample_bytree=0.55, subsample=0.8, subsample_freq=1, reg_alpha=2.0, reg_lambda=25.0,
            cat_smooth=100.0, cat_l2=50.0, min_data_per_group=200, n_estimators=280, n_jobs=N_THREADS, verbose=-1,
        ),
        X_tr_act_nod, y_act_i32, g_act, days_act, X_te_nod, test_meta,
        day_weights={0: 1.0, 1: 1.0, 2: 1.0, 3: 2.0, 4: 2.0},
    )

    # 5. xgb_ndcg_v3_w34 (2 seeds)
    xgb_path = PRED_DIR / "full5_xgb_ndcg_v3_w34.parquet"
    if xgb_path.exists():
        print("[SKIP] full5_xgb_ndcg_v3_w34 already exists.")
        preds_full5["xgb_ndcg_v3_w34"] = pd.read_parquet(xgb_path, columns=["score"])["score"].to_numpy()
    else:
        t_x = time.time()
        q_days = pd.Series(days_act).groupby(qid_act, sort=False).first().to_numpy()
        w_grp = np.array([w34_map.get(int(d), 1.0) for d in q_days], dtype=np.float32)
        p_xgb = np.zeros(len(X_te_nod), dtype=np.float64)
        for sd in [SEED + 21, SEED + 501]:
            m_xgb = xgb.XGBRanker(
                objective="rank:ndcg", ndcg_exp_gain=False, max_depth=6, learning_rate=0.04,
                subsample=0.8, colsample_bytree=0.65, min_child_weight=50, reg_alpha=1.0, reg_lambda=15.0,
                n_estimators=460, tree_method="hist", random_state=sd, n_jobs=N_THREADS,
            )
            m_xgb.fit(X_tr_act_nod, y_act_f32, qid=qid_act, sample_weight=w_grp, verbose=False)
            p_xgb += m_xgb.predict(X_te_nod) / 2.0
            del m_xgb
            gc.collect()
        _save_full5_pred("xgb_ndcg_v3_w34", test_meta, p_xgb)
        preds_full5["xgb_ndcg_v3_w34"] = p_xgb
        print(f"  [full5_xgb_ndcg_v3_w34] 2 seeds done in {time.time()-t_x:.1f}s")

    del X_tr_act_nod
    gc.collect()

    # 6. lgb_bayes_v3_all (Pointwise на ВСЕХ 3.24M строках)
    bay_path = PRED_DIR / "full5_lgb_bayes_v3_all.parquet"
    if bay_path.exists():
        print("[SKIP] full5_lgb_bayes_v3_all already exists.")
        preds_full5["lgb_bayes_v3_all"] = pd.read_parquet(bay_path, columns=["score"])["score"].to_numpy()
    else:
        t_b = time.time()
        m_act = lgb.LGBMClassifier(
            objective="binary", learning_rate=0.04, num_leaves=63, min_child_samples=150,
            colsample_bytree=0.7, subsample=0.8, subsample_freq=1, reg_alpha=1.0, reg_lambda=10.0,
            cat_smooth=100.0, cat_l2=50.0, n_estimators=580, random_state=SEED + 31, n_jobs=N_THREADS, verbose=-1,
        )
        m_act.fit(X_tr_nod, (y_all > 0).astype(np.int8), categorical_feature=["category"])
        p_act_te = m_act.predict_proba(X_te_nod)[:, 1]
        del m_act
        gc.collect()

        m_cnt = lgb.LGBMClassifier(
            objective="binary", learning_rate=0.04, num_leaves=63, min_child_samples=250,
            colsample_bytree=0.7, subsample=0.8, subsample_freq=1, reg_alpha=1.0, reg_lambda=20.0,
            cat_smooth=100.0, cat_l2=50.0, n_estimators=210, random_state=SEED + 32, n_jobs=N_THREADS, verbose=-1,
        )
        m_cnt.fit(X_tr_nod, (y_all == 3).astype(np.int8), categorical_feature=["category"])
        p_cnt_te = m_cnt.predict_proba(X_te_nod)[:, 1]
        del m_cnt
        gc.collect()

        p_bay = p_act_te + bayes_alpha * p_cnt_te
        _save_full5_pred("lgb_bayes_v3_all", test_meta, p_bay)
        preds_full5["lgb_bayes_v3_all"] = p_bay
        print(f"  [full5_lgb_bayes_v3_all] done in {time.time()-t_b:.1f}s")

    del X_tr_nod, X_te_nod
    gc.collect()

    # 7. cb_yetirank_v3 (CatBoost YetiRank numeric + category + location_id, если в ансамбле)
    if "cb_yetirank_v3" in models_order:
        cb_path = PRED_DIR / "full5_cb_yetirank_v3.parquet"
        if cb_path.exists():
            print("[SKIP] full5_cb_yetirank_v3 already exists.")
            preds_full5["cb_yetirank_v3"] = pd.read_parquet(cb_path, columns=["score"])["score"].to_numpy()
        else:
            t_c = time.time()
            X_cb_tr = X_tr_all.loc[active_mask].reset_index(drop=True)
            X_cb_te = X_te_all.reset_index(drop=True)
            del X_tr_all, X_te_all
            gc.collect()

            cat_cols = [c for c in CAT_COLS if c in X_cb_tr.columns]
            qid_te = pd.factorize(test_meta["search_id"], sort=False)[0]
            pool_tr = cb.Pool(X_cb_tr, y_act_i32.astype(np.float32), group_id=qid_act, cat_features=cat_cols)
            model_cb = cb.CatBoostRanker(
                loss_function="YetiRank", iterations=450, depth=6, learning_rate=0.10,
                random_seed=SEED + 41, thread_count=N_THREADS, allow_writing_files=False, verbose=100,
            )
            model_cb.fit(pool_tr)
            del pool_tr, X_cb_tr
            gc.collect()
            p_cb = model_cb.predict(cb.Pool(X_cb_te, group_id=qid_te, cat_features=cat_cols))
            del model_cb, X_cb_te
            gc.collect()
            _save_full5_pred("cb_yetirank_v3", test_meta, p_cb)
            preds_full5["cb_yetirank_v3"] = p_cb
            print(f"  [full5_cb_yetirank_v3] done in {time.time()-t_c:.1f}s")
    else:
        del X_tr_all, X_te_all
        gc.collect()

    # Собираем финальный Full-5-Day Slice-Aware ансамбль
    sids_te = test_meta["search_id"].to_numpy()
    has_next_te = (
        pd.read_parquet(CACHE_DIR / "group_f2plus_test.parquet", columns=["search_frac_has_next"])["search_frac_has_next"]
        > 0
    ).to_numpy()

    Z_full5 = np.column_stack([_ws_zscore(sids_te, preds_full5[m]) for m in models_order])
    if use_anchor_a:
        z_sub02_te = _build_sub02_zscore(sids_te, is_oof=False)
        Z_full5_a = np.column_stack([Z_full5, z_sub02_te])
    else:
        Z_full5_a = Z_full5

    full5_score = np.where(has_next_te, Z_full5 @ w_b, Z_full5_a @ w_a)
    test_sub_df = test_meta[["search_id", "item_id", "pctr"]].copy()
    txt6 = make_submission(test_sub_df, full5_score, "sub06_full5_v3_zoo")

    lodo_win = pd.read_parquet(PRED_DIR / "exp12_lodo5_winner.parquet", columns=["score"])["score"].to_numpy()
    super_score = 0.45 * _ws_zscore(sids_te, lodo_win) + 0.55 * _ws_zscore(sids_te, full5_score)
    txt7 = make_submission(test_sub_df, super_score, "sub07_final_super_ensemble")

    print(f"DONE full5 retrain in {time.time()-t0:.1f}s!\n  Attempt #6: {txt6}\n  Attempt #7: {txt7}")


if __name__ == "__main__":
    main()

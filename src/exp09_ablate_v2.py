"""Exp 09: Построение и честная абляция Group F1 и Group F2 на LODO5 и d3+d4."""
from __future__ import annotations

import gc
import time
import pandas as pd

from .config import CACHE_DIR, OOF_DIR
from .data import load_test, load_train
from .exp08_pointwise import _log_p2
from .features_v2 import build_group_f1, build_group_f2
from .metrics import evaluate_oof, paired_comparison
from .train_eval import _active_query_row_mask, _load_oof, _run_lgb_lodo5, _save_preds


def main():
    t0 = time.time()
    train_meta = load_train([
        "search_id", "item_id", "day", "pctr", "target",
        "query", "title", "user_logcat_median_view_price_7d",
    ])
    test_meta = load_test([
        "search_id", "item_id", "day", "pctr", "query", "title", "user_logcat_median_view_price_7d",
    ])
    ga_tr = pd.read_parquet(CACHE_DIR / "group_a_train.parquet")
    ga_te = pd.read_parquet(CACHE_DIR / "group_a_test.parquet")
    gb_tr = pd.read_parquet(CACHE_DIR / "group_b_train.parquet")
    gb_te = pd.read_parquet(CACHE_DIR / "group_b_test.parquet")
    gc_tr = pd.read_parquet(CACHE_DIR / "group_c_train.parquet")
    gc_te = pd.read_parquet(CACHE_DIR / "group_c_test.parquet")

    t1 = time.time()
    f1_tr, f1_te = build_group_f1(train_meta, test_meta, ga_tr, ga_te, gb_tr, gb_te, gc_tr, gc_te)
    print(f"Group F1: {f1_tr.shape[1]} признаков ({time.time() - t1:.1f}s)")

    t2 = time.time()
    f2_tr = build_group_f2(train_meta, gb_tr, "train")
    f2_te = build_group_f2(test_meta, gb_te, "test")
    print(f"Group F2: {f2_tr.shape[1]} признаков ({time.time() - t2:.1f}s)")

    active_mask = _active_query_row_mask(train_meta)
    days = train_meta["day"].to_numpy()
    tuned_params = dict(
        learning_rate=0.04, num_leaves=63, min_child_samples=100,
        colsample_bytree=0.7, subsample=0.8, reg_alpha=1.0, reg_lambda=10.0, n_estimators=3000,
    )

    # Exp 09a: A+B+C+D + F1 vs lgb_xendcg_v1
    X_tr_f1 = pd.concat([ga_tr, gb_tr, gc_tr, f1_tr], axis=1)
    X_te_f1 = pd.concat([ga_te, gb_te, gc_te, f1_te], axis=1)

    if not (OOF_DIR / "lgb_xendcg_v2_f1.parquet").exists():
        t_run = time.time()
        oof1, te1, tf1, bi1 = _run_lgb_lodo5(
            "lgb_xendcg_v2_f1", train_meta, test_meta, X_tr_f1, X_te_f1, active_mask,
            use_group_d=True, objective="rank_xendcg", params=tuned_params,
        )
        _save_preds("lgb_xendcg_v2_f1", train_meta, oof1, test_meta, te1)
        df_ev = train_meta.assign(lgb_xendcg_v2_f1=oof1, lgb_xendcg_v1=_load_oof("lgb_xendcg_v1"))
        res1 = evaluate_oof(df_ev, "lgb_xendcg_v2_f1")
        comp1 = paired_comparison(df_ev, "lgb_xendcg_v1", "lgb_xendcg_v2_f1")
        d34_1 = paired_comparison(df_ev.loc[days >= 3], "lgb_xendcg_v1", "lgb_xendcg_v2_f1")
        _log_p2(
            "Exp 09a", "LightGBM rank_xendcg + Group F1 (корпусный BM25, char-ngrams, интенты, консенсус, интеракции)",
            "Добавляем сдвигоустойчивые текстовые и cross-признаки Group F1 к базе v1.",
            res1, comp=comp1, comp_base="lgb_xendcg_v1", d34_comp=d34_1,
            top_features=tf1, extra=f"Признаков={X_tr_f1.shape[1]-1}+D, время={time.time()-t_run:.1f}s, best_iters={bi1}",
        )
    else:
        oof1 = _load_oof("lgb_xendcg_v2_f1")
        res1 = evaluate_oof(train_meta.assign(s=oof1), "s")

    res_v1 = evaluate_oof(train_meta.assign(s=_load_oof("lgb_xendcg_v1")), "s")
    d34_v1 = 0.5 * (res_v1["by_day"][3] + res_v1["by_day"][4])
    d34_1_val = 0.5 * (res1["by_day"][3] + res1["by_day"][4])
    keep_f1 = (res1["ndcg10"] - res_v1["ndcg10"] > 0.0001) and (d34_1_val - d34_v1 >= -0.0005)
    prev_name = "lgb_xendcg_v2_f1" if keep_f1 else "lgb_xendcg_v1"
    prev_res = res1 if keep_f1 else res_v1

    # Exp 09b: best + F2
    X_tr_best = X_tr_f1 if keep_f1 else pd.concat([ga_tr, gb_tr, gc_tr], axis=1)
    X_te_best = X_te_f1 if keep_f1 else pd.concat([ga_te, gb_te, gc_te], axis=1)
    f2_cols = list(f2_tr.columns)
    X_tr_f2 = pd.concat([X_tr_best, f2_tr], axis=1)
    X_te_f2 = pd.concat([X_te_best, f2_te], axis=1)
    del X_tr_best, X_te_best
    if not keep_f1:
        del X_tr_f1, X_te_f1
    del ga_tr, ga_te, gb_tr, gb_te, gc_tr, gc_te, f1_tr, f1_te, f2_tr, f2_te
    gc.collect()

    if not (OOF_DIR / "lgb_xendcg_v2_f12.parquet").exists():
        t_run = time.time()
        oof2, te2, tf2, bi2 = _run_lgb_lodo5(
            "lgb_xendcg_v2_f12", train_meta, test_meta, X_tr_f2, X_te_f2, active_mask,
            use_group_d=True, objective="rank_xendcg", params=tuned_params,
        )
        _save_preds("lgb_xendcg_v2_f12", train_meta, oof2, test_meta, te2)
        df_ev2 = train_meta.assign(lgb_xendcg_v2_f12=oof2, prev=_load_oof(prev_name))
        res2 = evaluate_oof(df_ev2, "lgb_xendcg_v2_f12")
        comp2 = paired_comparison(df_ev2, "prev", "lgb_xendcg_v2_f12")
        d34_2 = paired_comparison(df_ev2.loc[days >= 3], "prev", "lgb_xendcg_v2_f12")
        _log_p2(
            "Exp 09b", "LightGBM rank_xendcg + Group F2 (внутридневные item/query статистики)",
            "Добавляем нормированные по объёму дня статистики item_id и query без утечки таргета.",
            res2, comp=comp2, comp_base=prev_name, d34_comp=d34_2,
            top_features=tf2, extra=f"keep_f1={keep_f1}, признаков={X_tr_f2.shape[1]-1}+D, время={time.time()-t_run:.1f}s, best_iters={bi2}",
        )
    else:
        oof2 = _load_oof("lgb_xendcg_v2_f12")
        res2 = evaluate_oof(train_meta.assign(s=oof2), "s")

    d34_prev = 0.5 * (prev_res["by_day"][3] + prev_res["by_day"][4])
    d34_2_val = 0.5 * (res2["by_day"][3] + res2["by_day"][4])
    keep_f2 = (res2["ndcg10"] - prev_res["ndcg10"] > 0.0001) and (d34_2_val - d34_prev >= -0.0005)
    win_name = "lgb_xendcg_v2_f12" if keep_f2 else prev_name
    if keep_f2:
        X_tr_win = X_tr_f2
        X_te_win = X_te_f2
    else:
        X_tr_win = X_tr_f2.drop(columns=f2_cols)
        X_te_win = X_te_f2.drop(columns=f2_cols)
        del X_tr_f2, X_te_f2
        gc.collect()

    # Exp 09c: удаление 6 дрейфующих сырых колонок истории
    drifting_cols = [
        "user_views_7d", "user_logcat_views_7d",
        "log1p_user_views_7d", "log1p_user_logcat_views_7d",
        "user_item_hours_since_view", "user_logcat_hours_since_view",
    ]
    X_tr_nd = X_tr_win.drop(columns=[c for c in drifting_cols if c in X_tr_win.columns])
    X_te_nd = X_te_win.drop(columns=[c for c in drifting_cols if c in X_te_win.columns])

    if not (OOF_DIR / "lgb_xendcg_v2_nodrift.parquet").exists():
        t_run = time.time()
        oof3, te3, tf3, bi3 = _run_lgb_lodo5(
            "lgb_xendcg_v2_nodrift", train_meta, test_meta, X_tr_nd, X_te_nd, active_mask,
            use_group_d=True, objective="rank_xendcg", params=tuned_params,
        )
        _save_preds("lgb_xendcg_v2_nodrift", train_meta, oof3, test_meta, te3)
        df_ev3 = train_meta.assign(lgb_xendcg_v2_nodrift=oof3, win=_load_oof(win_name))
        res3 = evaluate_oof(df_ev3, "lgb_xendcg_v2_nodrift")
        comp3 = paired_comparison(df_ev3, "win", "lgb_xendcg_v2_nodrift")
        d34_3 = paired_comparison(df_ev3.loc[days >= 3], "win", "lgb_xendcg_v2_nodrift")
        _log_p2(
            "Exp 09c", "LightGBM rank_xendcg без 6 дрейфующих сырых колонок истории",
            "Убираем сырые абсолютные часы и объёмы просмотров (заморозка на тесте), оставляя только разности, доли и ранги.",
            res3, comp=comp3, comp_base=win_name, d34_comp=d34_3,
            top_features=tf3, extra=f"keep_f1={keep_f1}, keep_f2={keep_f2}, признаков={X_tr_nd.shape[1]-1}+D, время={time.time()-t_run:.1f}s, best_iters={bi3}",
        )

    print(f"Exp 09 завершён за {time.time() - t0:.1f}s (keep_f1={keep_f1}, keep_f2={keep_f2})")


if __name__ == "__main__":
    main()

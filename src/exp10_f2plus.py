"""Exp 10: Хронологическая траектория Group F2+ (uniform & weighted на d3-d4) + упаковка Попытки #4."""
from __future__ import annotations

import gc
import time
import numpy as np
import pandas as pd

from .config import CACHE_DIR, OOF_DIR
from .data import load_test, load_train
from .exp08_pointwise import _d34_mean, _log_p2
from .metrics import evaluate_oof, paired_comparison
from .submit import make_submission
from .train_eval import (
    _active_query_row_mask,
    _load_oof,
    _load_pred,
    _run_lgb_lodo5,
    _save_preds,
    _ws_zscore,
)

DRIFTING_COLS = [
    "user_views_7d",
    "user_logcat_views_7d",
    "log1p_user_views_7d",
    "log1p_user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_hours_since_view",
]

LTR_V1_NAMES = [
    "lgb_lambdarank_v1",
    "lgb_xendcg_v1",
    "cb_yetirank_v1",
    "cb_querysoftmax_v1",
    "xgb_ndcg_v1",
]
PW_ALL_NAMES = [
    "lgb_bayes_decomp_all",
    "lgb_multiclass_all",
    "lgb_tweedie_all",
]


def _load_v3_features(split_name: str) -> pd.DataFrame:
    parts = [
        pd.read_parquet(CACHE_DIR / f"group_{g}_{split_name}.parquet")
        for g in ("a", "b", "c", "f2", "f2plus")
    ]
    df = pd.concat(parts, axis=1)
    del parts
    drop_now = [c for c in DRIFTING_COLS if c in df.columns]
    if drop_now:
        df = df.drop(columns=drop_now)
    gc.collect()
    return df


def _build_sub02_zscore(sids: np.ndarray, is_oof: bool) -> np.ndarray:
    loader = _load_oof if is_oof else _load_pred
    z_ltr = sum(_ws_zscore(sids, loader(m)) for m in LTR_V1_NAMES) / len(LTR_V1_NAMES)
    z_pw = sum(_ws_zscore(sids, loader(m)) for m in PW_ALL_NAMES) / len(PW_ALL_NAMES)
    return 0.80 * z_ltr + 0.20 * z_pw


def main():
    t0 = time.time()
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
    print(f"Loaded v3 nodrift+F2+ features: train={X_tr.shape}, test={X_te.shape}")

    active_mask = _active_query_row_mask(train_meta)
    days = train_meta["day"].to_numpy()
    tuned_params = dict(
        learning_rate=0.04,
        num_leaves=63,
        min_child_samples=100,
        colsample_bytree=0.7,
        subsample=0.8,
        reg_alpha=1.0,
        reg_lambda=10.0,
        n_estimators=3000,
    )

    oof_09c = _load_oof("lgb_xendcg_v2_nodrift")
    res_09c = evaluate_oof(train_meta.assign(s=oof_09c), "s")
    d34_09c = _d34_mean(res_09c)

    # Exp 10a: lgb_xendcg_v3_f2plus (uniform weights)
    if not (OOF_DIR / "lgb_xendcg_v3_f2plus.parquet").exists():
        t_run = time.time()
        oof_10a, te_10a, tf_10a, bi_10a = _run_lgb_lodo5(
            "lgb_xendcg_v3_f2plus",
            train_meta,
            test_meta,
            X_tr,
            X_te,
            active_mask,
            use_group_d=True,
            objective="rank_xendcg",
            params=tuned_params,
        )
        _save_preds("lgb_xendcg_v3_f2plus", train_meta, oof_10a, test_meta, te_10a)
        df_ev = train_meta.assign(lgb_xendcg_v3_f2plus=oof_10a, base=oof_09c)
        res_10a = evaluate_oof(df_ev, "lgb_xendcg_v3_f2plus")
        comp_10a = paired_comparison(df_ev, "base", "lgb_xendcg_v3_f2plus")
        d34_comp_10a = paired_comparison(df_ev.loc[days >= 3], "base", "lgb_xendcg_v3_f2plus")
        _log_p2(
            "Exp 10a",
            "LightGBM rank_xendcg + Group F2+ (хронология pctr по item_age_days)",
            "Добавляем хронологические скачки next1/fut_max/sameq/session-pair LOO к nodrift+F2.",
            res_10a,
            comp=comp_10a,
            comp_base="lgb_xendcg_v2_nodrift",
            d34_comp=d34_comp_10a,
            top_features=tf_10a,
            extra=f"признаков={X_tr.shape[1]-1}+D, время={time.time()-t_run:.1f}s, best_iters={bi_10a}",
        )
    else:
        oof_10a = _load_oof("lgb_xendcg_v3_f2plus")
        te_10a = _load_pred("lgb_xendcg_v3_f2plus")
        res_10a = evaluate_oof(train_meta.assign(s=oof_10a), "s")

    d34_10a = _d34_mean(res_10a)
    if (res_10a["ndcg10"] <= res_09c["ndcg10"]) or (d34_10a <= d34_09c):
        print(
            f"STOP GUARD: Exp 10a did not beat Exp 09c! "
            f"LODO5: {res_10a['ndcg10']:.6f} vs {res_09c['ndcg10']:.6f}, "
            f"d3+d4: {d34_10a:.6f} vs {d34_09c:.6f}"
        )
        return

    # Exp 10b: lgb_xendcg_v3_f2plus_w34 (d3 & d4 weighted 3x)
    if not (OOF_DIR / "lgb_xendcg_v3_f2plus_w34.parquet").exists():
        t_run = time.time()
        day_weights = {0: 1.0, 1: 1.0, 2: 1.0, 3: 3.0, 4: 3.0}
        oof_10b, te_10b, tf_10b, bi_10b = _run_lgb_lodo5(
            "lgb_xendcg_v3_f2plus_w34",
            train_meta,
            test_meta,
            X_tr,
            X_te,
            active_mask,
            use_group_d=True,
            objective="rank_xendcg",
            params=tuned_params,
            day_weights=day_weights,
        )
        _save_preds("lgb_xendcg_v3_f2plus_w34", train_meta, oof_10b, test_meta, te_10b)
        df_ev2 = train_meta.assign(
            lgb_xendcg_v3_f2plus_w34=oof_10b,
            v10a=oof_10a,
            v09c=oof_09c,
        )
        res_10b = evaluate_oof(df_ev2, "lgb_xendcg_v3_f2plus_w34")
        comp_vs_10a = paired_comparison(df_ev2, "v10a", "lgb_xendcg_v3_f2plus_w34")
        d34_vs_10a = paired_comparison(df_ev2.loc[days >= 3], "v10a", "lgb_xendcg_v3_f2plus_w34")
        comp_vs_09c = paired_comparison(df_ev2, "v09c", "lgb_xendcg_v3_f2plus_w34")
        d34_vs_09c = paired_comparison(df_ev2.loc[days >= 3], "v09c", "lgb_xendcg_v3_f2plus_w34")
        print(
            f"Paired vs lgb_xendcg_v2_nodrift: LODO5 Δ={comp_vs_09c['delta']:+.6f} "
            f"[{comp_vs_09c['ci95_low']:+.6f}, {comp_vs_09c['ci95_high']:+.6f}], "
            f"d3+d4 Δ={d34_vs_09c['delta']:+.6f}"
        )
        _log_p2(
            "Exp 10b",
            "LightGBM rank_xendcg + Group F2+ с весами режима d3-d4 (3x)",
            "Усиливаем веса дней 3 и 4 (3.0x против 1.0x на d0-d2), совпадающих с онлайн-режимом теста.",
            res_10b,
            comp=comp_vs_10a,
            comp_base="lgb_xendcg_v3_f2plus",
            d34_comp=d34_vs_10a,
            top_features=tf_10b,
            extra=(
                f"vs lgb_xendcg_v2_nodrift: LODO5 Δ={comp_vs_09c['delta']:+.6f}, d3+d4 Δ={d34_vs_09c['delta']:+.6f}; "
                f"время={time.time()-t_run:.1f}s, best_iters={bi_10b}"
            ),
        )
    else:
        oof_10b = _load_oof("lgb_xendcg_v3_f2plus_w34")
        te_10b = _load_pred("lgb_xendcg_v3_f2plus_w34")

    del X_tr, X_te
    gc.collect()

    # Сравнение 5 кандидатов по OOF (выбираем максимум d3+d4, тай-брейк LODO5)
    sids_tr = train_meta["search_id"].to_numpy()
    sids_te = test_meta["search_id"].to_numpy()

    z_10a_oof = _ws_zscore(sids_tr, oof_10a)
    z_10b_oof = _ws_zscore(sids_tr, oof_10b)
    z_sub02_oof = _build_sub02_zscore(sids_tr, is_oof=True)

    z_10a_te = _ws_zscore(sids_te, te_10a)
    z_10b_te = _ws_zscore(sids_te, te_10b)
    z_sub02_te = _build_sub02_zscore(sids_te, is_oof=False)

    base_cands = [
        ("10a_pure", z_10a_oof, z_10a_te),
        ("10b_pure", z_10b_oof, z_10b_te),
        ("0.50*10a + 0.50*10b", 0.50 * z_10a_oof + 0.50 * z_10b_oof, 0.50 * z_10a_te + 0.50 * z_10b_te),
    ]
    best_10_name, best_10_oof, best_10_te, best_10_d34 = None, None, None, -1.0
    print("\n=== OOF Candidate Comparison ===")
    results = []
    ev_df = train_meta[["search_id", "item_id", "day", "target"]].copy()
    for label, oof_sc, te_sc in base_cands:
        ev_df["sc"] = oof_sc
        r = evaluate_oof(ev_df, "sc")
        d34 = _d34_mean(r)
        results.append((d34, r["ndcg10"], label, oof_sc, te_sc, r))
        print(f"  {label:28s} | LODO5={r['ndcg10']:.6f} | d3+d4={d34:.6f} | d4={r['by_day'][4]:.6f}")
        if d34 > best_10_d34:
            best_10_d34 = d34
            best_10_name, best_10_oof, best_10_te = label, oof_sc, te_sc

    extra_cands = [
        (
            f"0.20*sub02 + 0.80*({best_10_name})",
            0.20 * z_sub02_oof + 0.80 * best_10_oof,
            0.20 * z_sub02_te + 0.80 * best_10_te,
        ),
        (
            "0.15*sub02 + 0.45*10a + 0.40*10b",
            0.15 * z_sub02_oof + 0.45 * z_10a_oof + 0.40 * z_10b_oof,
            0.15 * z_sub02_te + 0.45 * z_10a_te + 0.40 * z_10b_te,
        ),
    ]
    for label, oof_sc, te_sc in extra_cands:
        ev_df["sc"] = oof_sc
        r = evaluate_oof(ev_df, "sc")
        d34 = _d34_mean(r)
        results.append((d34, r["ndcg10"], label, oof_sc, te_sc, r))
        print(f"  {label:28s} | LODO5={r['ndcg10']:.6f} | d3+d4={d34:.6f} | d4={r['by_day'][4]:.6f}")

    results.sort(key=lambda x: (x[0], x[1]), reverse=True)
    win_d34, win_lodo, win_label, _, win_te, win_r = results[0]
    print(f"\nWINNER for Attempt #4: {win_label} | LODO5={win_lodo:.6f} | d3+d4={win_d34:.6f} | d4={win_r['by_day'][4]:.6f}")

    test_sub_df = test_meta[["search_id", "item_id", "pctr"]].copy()
    txt_path = make_submission(test_sub_df, win_te, "sub04_exp10_f2plus")
    print(f"Packed Stepik Attempt #4: {txt_path} (total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()

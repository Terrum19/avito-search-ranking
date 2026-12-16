"""Exp 11: Полный разнородный v3 Model Zoo на nodrift + Group F2+ (последовательно, безопасно по RAM)."""
from __future__ import annotations

import argparse
import gc
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb

from .config import CACHE_DIR, N_THREADS, OOF_DIR, SEED
from .data import load_test, load_train
from .exp08_pointwise import _d34_mean, _log_p2, _train_lgb_pointwise
from .exp10_f2plus import _load_v3_features
from .metrics import evaluate_oof, paired_comparison
from .train_eval import (
    _active_query_row_mask,
    _build_fold_frames,
    _load_oof,
    _load_pred,
    _run_cb_lodo5,
    _run_lgb_lodo5,
    _save_preds,
)

BASE_MODEL = "lgb_xendcg_v3_f2plus_w34"


def _slice_summary(train_meta: pd.DataFrame, has_next_mask: np.ndarray, scores: np.ndarray) -> str:
    days = train_meta["day"].to_numpy()
    df = train_meta[["search_id", "item_id", "day", "target"]].copy()
    df["s"] = scores
    r_a = evaluate_oof(df.loc[(days >= 3) & (~has_next_mask)], "s")
    r_b = evaluate_oof(df.loc[(days >= 3) & has_next_mask], "s")
    tw = 0.603 * r_a["ndcg10"] + 0.397 * r_b["ndcg10"]
    return f"SliceA={r_a['ndcg10']:.6f} | SliceB={r_b['ndcg10']:.6f} | TestW_d34={tw:.6f}"


def _run_xgb_v3_lodo5(
    exp_name: str,
    train_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    active_mask: np.ndarray,
    day_weights: Optional[Dict[int, float]] = None,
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
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.65,
        min_child_weight=50,
        reg_alpha=1.0,
        reg_lambda=15.0,
        n_estimators=2500,
        early_stopping_rounds=100,
        tree_method="hist",
        random_state=SEED + 21,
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
            use_group_d=True, drop_cols=["location_id"],
        )
        feat_names = list(X_f_tr.columns)

        w_grp = None
        if day_weights is not None:
            q_days = pd.Series(days[tr_m]).groupby(qid_tr_all[tr_m], sort=False).first().to_numpy()
            w_grp = np.array([day_weights.get(int(d), 1.0) for d in q_days], dtype=np.float32)

        model = xgb.XGBRanker(**default_params)
        model.fit(
            X_f_tr, y[tr_m], qid=qid_tr_all[tr_m], sample_weight=w_grp,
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

        del model, X_f_tr, X_f_val_all, X_f_val_act, X_f_te
        gc.collect()

    imp_norm = 100.0 * imp_sum / (imp_sum.sum() + 1e-9)
    top_feats = sorted(zip(feat_names, imp_norm.tolist()), key=lambda x: -x[1])
    return oof, test_pred, top_feats, best_iters


def _log_v3_model(
    exp_id: str,
    name: str,
    title: str,
    hypothesis: str,
    train_meta: pd.DataFrame,
    has_next_mask: np.ndarray,
    oof: np.ndarray,
    base_oof: np.ndarray,
    tf: Optional[List[Tuple[str, float]]],
    extra: str,
):
    days = train_meta["day"].to_numpy()
    df_ev = train_meta[["search_id", "item_id", "day", "target"]].copy()
    df_ev[name] = oof
    df_ev["base"] = base_oof
    res = evaluate_oof(df_ev, name)
    comp = paired_comparison(df_ev, "base", name)
    d34_comp = paired_comparison(df_ev.loc[days >= 3], "base", name)
    sl_info = _slice_summary(train_meta, has_next_mask, oof)
    _log_p2(
        exp_id,
        title,
        hypothesis,
        res,
        comp=comp,
        comp_base=BASE_MODEL,
        d34_comp=d34_comp,
        top_features=tf,
        extra=f"{sl_info}; {extra}",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        choices=[
            "lgb_lambdarank_v3_w34",
            "lgb_xendcg_v3_deep",
            "xgb_ndcg_v3_w34",
            "lgb_bin_action_v3_all",
            "lgb_bin_contact_v3_all",
            "cb_yetirank_text_v3",
            "cb_yetirank_v3",
        ],
    )
    args = parser.parse_args()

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
    has_next_mask = (
        pd.read_parquet(CACHE_DIR / "group_f2plus_train.parquet", columns=["search_frac_has_next"])["search_frac_has_next"]
        > 0
    ).to_numpy()
    active_mask = _active_query_row_mask(train_meta)
    base_oof = _load_oof(BASE_MODEL)
    print(f"Base {BASE_MODEL}: {_slice_summary(train_meta, has_next_mask, base_oof)}")

    for mname in args.models:
        if (OOF_DIR / f"{mname}.parquet").exists():
            print(f"[SKIP] {mname} already exists.")
            continue

        t_run = time.time()
        print(f"\n=== Training {mname} ===")

        if mname == "lgb_lambdarank_v3_w34":
            oof, te, tf, bi = _run_lgb_lodo5(
                mname, train_meta, test_meta, X_tr, X_te, active_mask,
                use_group_d=True, objective="lambdarank",
                day_weights={0: 1.0, 1: 1.0, 2: 1.0, 3: 3.0, 4: 3.0},
                params=dict(
                    learning_rate=0.04, num_leaves=63, min_child_samples=100,
                    colsample_bytree=0.7, subsample=0.8, reg_alpha=1.0, reg_lambda=10.0,
                    n_estimators=3000, label_gain=[0, 1, 2, 3], lambdarank_truncation_level=30,
                    random_state=SEED + 11,
                ),
            )
            _save_preds(mname, train_meta, oof, test_meta, te)
            _log_v3_model(
                "Exp 11a", mname, f"LightGBM LambdaRank v3 ({mname})",
                "Другая функция потерь (lambdarank с trunc=30) на nodrift+F2+ с весами d3-d4 (3x).",
                train_meta, has_next_mask, oof, base_oof, tf,
                f"время={time.time()-t_run:.1f}s, best_iters={bi}",
            )

        elif mname == "lgb_xendcg_v3_deep":
            oof, te, tf, bi = _run_lgb_lodo5(
                mname, train_meta, test_meta, X_tr, X_te, active_mask,
                use_group_d=True, objective="rank_xendcg",
                day_weights={0: 1.0, 1: 1.0, 2: 1.0, 3: 2.0, 4: 2.0},
                params=dict(
                    learning_rate=0.03, num_leaves=127, min_child_samples=150,
                    colsample_bytree=0.55, subsample=0.8, reg_alpha=2.0, reg_lambda=25.0,
                    n_estimators=3500, random_state=SEED + 100,
                ),
            )
            _save_preds(mname, train_meta, oof, test_meta, te)
            _log_v3_model(
                "Exp 11b", mname, f"LightGBM rank_xendcg Deep ({mname})",
                "Глубокие деревья (num_leaves=127, colsample=0.55, w34=2x) для сложных интеракций.",
                train_meta, has_next_mask, oof, base_oof, tf,
                f"время={time.time()-t_run:.1f}s, best_iters={bi}",
            )

        elif mname == "xgb_ndcg_v3_w34":
            oof, te, tf, bi = _run_xgb_v3_lodo5(
                mname, train_meta, test_meta, X_tr, X_te, active_mask,
                day_weights={0: 1.0, 1: 1.0, 2: 1.0, 3: 3.0, 4: 3.0},
            )
            _save_preds(mname, train_meta, oof, test_meta, te)
            _log_v3_model(
                "Exp 11c", mname, f"XGBoost rank:ndcg v3 ({mname})",
                "Другое семейство градиентного бустинга (XGBoost depth-wise, w34=3x на группах).",
                train_meta, has_next_mask, oof, base_oof, tf,
                f"время={time.time()-t_run:.1f}s, best_iters={bi}",
            )

        elif mname == "lgb_bin_action_v3_all":
            y_act = (train_meta["target"].to_numpy() > 0).astype(np.int8)
            oof, te, tf, bi, sec = _train_lgb_pointwise(
                mname, "binary",
                dict(
                    objective="binary", metric="binary_logloss",
                    learning_rate=0.04, num_leaves=63, min_child_samples=150,
                    colsample_bytree=0.7, subsample=0.8, subsample_freq=1,
                    reg_alpha=1.0, reg_lambda=10.0, cat_smooth=100.0, cat_l2=50.0,
                    n_estimators=2500, random_state=SEED + 31, n_jobs=N_THREADS, verbose=-1,
                ),
                y_act, train_meta, test_meta, X_tr, X_te,
            )
            _log_v3_model(
                "Exp 11d", mname, f"LightGBM Binary Action на ВСЕХ 3.24M строках ({mname})",
                "Pointwise P(target>0) на всех 95k выдачах (включая нулевые) для усиления Slice A.",
                train_meta, has_next_mask, oof, base_oof, tf,
                f"время={sec:.1f}s, best_iters={bi}",
            )

        elif mname == "lgb_bin_contact_v3_all":
            y_cnt = (train_meta["target"].to_numpy() == 3).astype(np.int8)
            oof, te, tf, bi, sec = _train_lgb_pointwise(
                mname, "binary",
                dict(
                    objective="binary", metric="binary_logloss",
                    learning_rate=0.04, num_leaves=63, min_child_samples=250,
                    colsample_bytree=0.7, subsample=0.8, subsample_freq=1,
                    reg_alpha=1.0, reg_lambda=20.0, cat_smooth=100.0, cat_l2=50.0,
                    n_estimators=2000, random_state=SEED + 32, n_jobs=N_THREADS, verbose=-1,
                ),
                y_cnt, train_meta, test_meta, X_tr, X_te,
            )
            _log_v3_model(
                "Exp 11e", mname, f"LightGBM Binary Contact на ВСЕХ 3.24M строках ({mname})",
                "Специализированная модель P(target=3) на всех 3.24M показах.",
                train_meta, has_next_mask, oof, base_oof, tf,
                f"время={sec:.1f}s, best_iters={bi}",
            )

        elif mname == "cb_yetirank_text_v3":
            text_tr = train_meta[["query", "title"]].fillna("")
            text_te = test_meta[["query", "title"]].fillna("")
            oof, te, tf, bi = _run_cb_lodo5(
                mname, "YetiRank", train_meta, test_meta, X_tr, X_te, active_mask,
                use_group_d=True, text_df_tr=text_tr, text_df_te=text_te,
                iterations=1000, depth=6, learning_rate=0.10,
            )
            _save_preds(mname, train_meta, oof, test_meta, te)
            _log_v3_model(
                "Exp 11f", mname, f"CatBoost YetiRank + native text_features ({mname})",
                "Симметричные деревья CatBoost с нативным текстом (query, title) и location_id.",
                train_meta, has_next_mask, oof, base_oof, tf,
                f"время={time.time()-t_run:.1f}s, best_iters={bi}",
            )

        elif mname == "cb_yetirank_v3":
            oof, te, tf, bi = _run_cb_lodo5(
                mname, "YetiRank", train_meta, test_meta, X_tr, X_te, active_mask,
                use_group_d=True, text_df_tr=None, text_df_te=None,
                iterations=1000, depth=6, learning_rate=0.10,
            )
            _save_preds(mname, train_meta, oof, test_meta, te)
            _log_v3_model(
                "Exp 11f", mname, f"CatBoost YetiRank v3 numeric ({mname})",
                "Симметричные деревья CatBoost (YetiRank) с category, location_id и Group F2+ (без медленных text_features).",
                train_meta, has_next_mask, oof, base_oof, tf,
                f"время={time.time()-t_run:.1f}s, best_iters={bi}",
            )

        gc.collect()

    # Байесовская комбинация P(action) + alpha * P(contact) -> lgb_bayes_v3_all
    if (
        (OOF_DIR / "lgb_bin_action_v3_all.parquet").exists()
        and (OOF_DIR / "lgb_bin_contact_v3_all.parquet").exists()
        and not (OOF_DIR / "lgb_bayes_v3_all.parquet").exists()
    ):
        p_act_oof = _load_oof("lgb_bin_action_v3_all")
        p_cnt_oof = _load_oof("lgb_bin_contact_v3_all")
        p_act_te = _load_pred("lgb_bin_action_v3_all")
        p_cnt_te = _load_pred("lgb_bin_contact_v3_all")
        days = train_meta["day"].to_numpy()

        best_alpha, best_tw, best_lodo = 3.0, -1.0, -1.0
        ev_df = train_meta[["search_id", "item_id", "day", "target"]].copy()
        for alpha in [1.0, 2.0, 3.0, 4.0]:
            sc = p_act_oof + alpha * p_cnt_oof
            ev_df["sc"] = sc
            r_all = evaluate_oof(ev_df, "sc")
            r_a = evaluate_oof(ev_df.loc[(days >= 3) & (~has_next_mask)], "sc")
            r_b = evaluate_oof(ev_df.loc[(days >= 3) & has_next_mask], "sc")
            tw = 0.603 * r_a["ndcg10"] + 0.397 * r_b["ndcg10"]
            print(f"  [lgb_bayes_v3_all] alpha={alpha:.1f}: LODO5={r_all['ndcg10']:.6f}, SliceA={r_a['ndcg10']:.6f}, SliceB={r_b['ndcg10']:.6f}, TestW_d34={tw:.6f}")
            if (tw, r_all["ndcg10"]) > (best_tw, best_lodo):
                best_tw, best_lodo, best_alpha = tw, r_all["ndcg10"], alpha

        bayes_oof = p_act_oof + best_alpha * p_cnt_oof
        bayes_te = p_act_te + best_alpha * p_cnt_te
        _save_preds("lgb_bayes_v3_all", train_meta, bayes_oof, test_meta, bayes_te)
        _log_v3_model(
            "Exp 11g", "lgb_bayes_v3_all",
            f"Байесовская декомпозиция P(action) + {best_alpha:.1f}*P(contact) v3",
            "Pointwise-ансамбль ожидаемой награды на всех 3.24M строках с подбором веса контакта.",
            train_meta, has_next_mask, bayes_oof, base_oof, None,
            f"best_alpha={best_alpha:.1f}",
        )


if __name__ == "__main__":
    main()

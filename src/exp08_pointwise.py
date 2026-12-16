"""Exp 08: Pointwise-модели на ВСЕХ 3.24M строках + байесовская декомпозиция клик/контакт."""
from __future__ import annotations

import gc
import time
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import CACHE_DIR, EXP_LOG, N_THREADS, OOF_DIR, PRED_DIR, SEED
from .data import load_test, load_train
from .features import build_group_d_domain_market_fold
from .metrics import evaluate_oof, paired_comparison
from .train_eval import _load_oof, _load_pred, _save_preds, _ws_zscore


def _d34_mean(res: Dict) -> float:
    return 0.5 * (res["by_day"][3] + res["by_day"][4])


def _log_p2(
    exp_id: str,
    title: str,
    hypothesis: str,
    res: Dict,
    comp: Dict | None = None,
    comp_base: str = "",
    d34_comp: Dict | None = None,
    top_features: List[Tuple[str, float]] | None = None,
    extra: str = "",
):
    d34 = _d34_mean(res)
    d4 = res["by_day"][4]
    days_str = " | ".join(f"d{d}={v:.6f}" for d, v in res["by_day"].items())
    lines = [
        f"## {exp_id}: {title}",
        f"- **Гипотеза / изменения:** {hypothesis}",
        f"- **LODO5 NDCG@10 (31 292):** `{res['ndcg10']:.6f}` | **`d3+d4` (12 335):** `{d34:.6f}` | **День 4:** `{d4:.6f}`",
        f"- **По дням:** {days_str}",
        f"- **Клики / Контакты:** click=`{res['click_only_ndcg10']:.6f}`, contact=`{res['contact_ndcg10']:.6f}`",
    ]
    if comp is not None:
        d34_str = f", `d3+d4` Δ=`{d34_comp['delta']:+.6f}`" if d34_comp is not None else ""
        lines.append(
            f"- **Парная разница LODO5 vs `{comp_base}`:** `{comp['delta']:+.6f}` ({comp['delta_pct']:+.2f}%), "
            f"95% ДИ `[{comp['ci95_low']:+.6f}, {comp['ci95_high']:+.6f}]`{d34_str} | "
            f"Δclick=`{comp['delta_click_only']:+.6f}`, Δcontact=`{comp['delta_contact']:+.6f}`"
        )
    if top_features:
        lines.append("- **Топ-10 признаков:** " + ", ".join(f"`{k}` ({v:.1f})" for k, v in top_features[:10]))
    if extra:
        lines.append(f"- **Детали:** {extra}")
    lines.append("")
    with EXP_LOG.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def _load_abc(split_name: str) -> pd.DataFrame:
    parts = [pd.read_parquet(CACHE_DIR / f"group_{g}_{split_name}.parquet") for g in ("a", "b", "c")]
    return pd.concat(parts, axis=1)


def _fold_frames_all_rows(
    train_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    val_m: np.ndarray,
):
    tr_m = ~val_m
    d_cols = ["category", "location_id", "price", "log1p_price", "log1p_item_age", "pctr"]
    d_tr_in = pd.concat([train_meta.loc[tr_m, ["search_id", "user_logcat_median_view_price_7d"]], X_tr.loc[tr_m, d_cols]], axis=1)
    d_val_in = pd.concat([train_meta.loc[val_m, ["search_id", "user_logcat_median_view_price_7d"]], X_tr.loc[val_m, d_cols]], axis=1)
    d_te_in = pd.concat([test_meta[["search_id", "user_logcat_median_view_price_7d"]], X_te[d_cols]], axis=1)

    d_tr, d_val, d_te = build_group_d_domain_market_fold(d_tr_in, d_val_in, d_te_in)
    Xf_tr = pd.concat([X_tr.loc[tr_m].reset_index(drop=True), d_tr.reset_index(drop=True)], axis=1).drop(columns=["location_id"])
    Xf_val = pd.concat([X_tr.loc[val_m].reset_index(drop=True), d_val.reset_index(drop=True)], axis=1).drop(columns=["location_id"])
    Xf_te = pd.concat([X_te.reset_index(drop=True), d_te.reset_index(drop=True)], axis=1).drop(columns=["location_id"])
    return Xf_tr, Xf_val, Xf_te


def _train_lgb_pointwise(
    name: str,
    kind: str,
    params: Dict,
    y_all: np.ndarray,
    train_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[str, float]], List[int], float]:
    days = train_meta["day"].to_numpy()
    oof = np.zeros(len(train_meta), dtype=np.float64)
    test_pred = np.zeros(len(test_meta), dtype=np.float64)
    oof_p3 = np.zeros(len(train_meta), dtype=np.float64) if kind == "multiclass" else None
    test_p3 = np.zeros(len(test_meta), dtype=np.float64) if kind == "multiclass" else None

    best_iters: List[int] = []
    imp_sum = None
    feat_names = None
    t0 = time.time()

    for val_day in range(5):
        val_m = days == val_day
        tr_m = ~val_m
        Xf_tr, Xf_val, Xf_te = _fold_frames_all_rows(train_meta, test_meta, X_tr, X_te, val_m)
        feat_names = list(Xf_tr.columns)

        if kind in ("binary", "multiclass"):
            model = lgb.LGBMClassifier(**params)
        else:
            model = lgb.LGBMRegressor(**params)

        model.fit(
            Xf_tr, y_all[tr_m],
            eval_set=[(Xf_val, y_all[val_m])],
            categorical_feature=["category"],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
        )
        bi = int(model.best_iteration_)
        best_iters.append(bi)

        if kind == "binary":
            oof[val_m] = model.predict_proba(Xf_val)[:, 1]
            test_pred += model.predict_proba(Xf_te)[:, 1] / 5.0
        elif kind == "multiclass":
            p_val = model.predict_proba(Xf_val)
            p_te = model.predict_proba(Xf_te)
            oof[val_m] = p_val[:, 1] + 3.0 * p_val[:, 2]
            test_pred += (p_te[:, 1] + 3.0 * p_te[:, 2]) / 5.0
            oof_p3[val_m] = p_val[:, 2]
            test_p3 += p_te[:, 2] / 5.0
        else:
            oof[val_m] = model.predict(Xf_val)
            test_pred += model.predict(Xf_te) / 5.0

        imp = model.booster_.feature_importance(importance_type="gain")
        imp_sum = imp if imp_sum is None else imp_sum + imp
        print(f"  [{name}] Fold day={val_day}: best_iter={bi}")

        del model, Xf_tr, Xf_val, Xf_te
        gc.collect()

    elapsed = time.time() - t0
    _save_preds(name, train_meta, oof, test_meta, test_pred)
    if kind == "multiclass":
        _save_preds("lgb_mc_p3_all", train_meta, oof_p3, test_meta, test_p3)

    imp_norm = 100.0 * imp_sum / (imp_sum.sum() + 1e-9)
    top_feats = sorted(zip(feat_names, imp_norm.tolist()), key=lambda x: -x[1])
    return oof, test_pred, top_feats, best_iters, elapsed


def main():
    train_meta = load_train(["search_id", "item_id", "day", "pctr", "target", "user_logcat_median_view_price_7d"])
    test_meta = load_test(["search_id", "item_id", "day", "pctr", "user_logcat_median_view_price_7d"])
    X_tr = _load_abc("train")
    X_te = _load_abc("test")
    y_raw = train_meta["target"].to_numpy()
    days = train_meta["day"].to_numpy()

    # 1. Binary Action: target > 0
    if not (OOF_DIR / "lgb_bin_action_all.parquet").exists():
        y_act = (y_raw > 0).astype(np.int8)
        oof, te, tf, bi, sec = _train_lgb_pointwise(
            "lgb_bin_action_all", "binary",
            dict(
                objective="binary", metric="binary_logloss",
                learning_rate=0.04, num_leaves=63, min_child_samples=150,
                colsample_bytree=0.7, subsample=0.8, subsample_freq=1,
                reg_alpha=1.0, reg_lambda=10.0, cat_smooth=100.0, cat_l2=50.0,
                n_estimators=2500, random_state=SEED, n_jobs=N_THREADS, verbose=-1,
            ),
            y_act, train_meta, test_meta, X_tr, X_te,
        )
        df_ev = train_meta.assign(lgb_bin_action_all=oof, lgb_xendcg_v1=_load_oof("lgb_xendcg_v1"))
        res = evaluate_oof(df_ev, "lgb_bin_action_all")
        comp = paired_comparison(df_ev, "lgb_xendcg_v1", "lgb_bin_action_all")
        d34_comp = paired_comparison(df_ev.loc[days >= 3], "lgb_xendcg_v1", "lgb_bin_action_all")
        _log_p2(
            "Exp 08a", "LightGBM Binary Action P(target>=1) на всех 3.24M строках",
            "Pointwise обучение на всех выдачах (включая 67% без действий) на Group A+B+C+D.",
            res, comp=comp, comp_base="lgb_xendcg_v1", d34_comp=d34_comp,
            top_features=tf, extra=f"Время={sec:.1f}s, best_iters={bi}",
        )

    # 2. Binary Contact: target == 3
    if not (OOF_DIR / "lgb_bin_contact_all.parquet").exists():
        y_cnt = (y_raw == 3).astype(np.int8)
        oof, te, tf, bi, sec = _train_lgb_pointwise(
            "lgb_bin_contact_all", "binary",
            dict(
                objective="binary", metric="binary_logloss",
                learning_rate=0.03, num_leaves=31, min_child_samples=300,
                colsample_bytree=0.6, subsample=0.8, subsample_freq=1,
                reg_alpha=2.0, reg_lambda=20.0, cat_smooth=150.0, cat_l2=50.0,
                n_estimators=2000, random_state=SEED + 1, n_jobs=N_THREADS, verbose=-1,
            ),
            y_cnt, train_meta, test_meta, X_tr, X_te,
        )
        df_ev = train_meta.assign(lgb_bin_contact_all=oof, lgb_xendcg_v1=_load_oof("lgb_xendcg_v1"))
        res = evaluate_oof(df_ev, "lgb_bin_contact_all")
        comp = paired_comparison(df_ev, "lgb_xendcg_v1", "lgb_bin_contact_all")
        d34_comp = paired_comparison(df_ev.loc[days >= 3], "lgb_xendcg_v1", "lgb_bin_contact_all")
        _log_p2(
            "Exp 08b", "LightGBM Binary Contact P(target=3) на всех 3.24M строках",
            "Специализированная сильно регуляризованная модель вероятности контакта на всех 3.24M показах.",
            res, comp=comp, comp_base="lgb_xendcg_v1", d34_comp=d34_comp,
            top_features=tf, extra=f"Время={sec:.1f}s, best_iters={bi}",
        )

    # 3. Multiclass (0, 1, 3) -> P(1) + 3*P(3)
    if not (OOF_DIR / "lgb_multiclass_all.parquet").exists():
        y_mc = np.where(y_raw == 3, 2, np.where(y_raw == 1, 1, 0)).astype(np.int8)
        oof, te, tf, bi, sec = _train_lgb_pointwise(
            "lgb_multiclass_all", "multiclass",
            dict(
                objective="multiclass", num_class=3, metric="multi_logloss",
                learning_rate=0.04, num_leaves=63, min_child_samples=150,
                colsample_bytree=0.7, subsample=0.8, subsample_freq=1,
                reg_alpha=1.0, reg_lambda=10.0, cat_smooth=100.0, cat_l2=50.0,
                n_estimators=2000, random_state=SEED + 2, n_jobs=N_THREADS, verbose=-1,
            ),
            y_mc, train_meta, test_meta, X_tr, X_te,
        )
        df_ev = train_meta.assign(lgb_multiclass_all=oof, lgb_xendcg_v1=_load_oof("lgb_xendcg_v1"))
        res = evaluate_oof(df_ev, "lgb_multiclass_all")
        comp = paired_comparison(df_ev, "lgb_xendcg_v1", "lgb_multiclass_all")
        d34_comp = paired_comparison(df_ev.loc[days >= 3], "lgb_xendcg_v1", "lgb_multiclass_all")
        _log_p2(
            "Exp 08c", "LightGBM Multiclass (0/1/3 -> P1 + 3*P3) на всех 3.24M строках",
            "Байесовски оптимальный скор E[target|x] = P(y=1) + 3*P(y=3) из 3-классовой вероятностной модели.",
            res, comp=comp, comp_base="lgb_xendcg_v1", d34_comp=d34_comp,
            top_features=tf, extra=f"Время={sec:.1f}s, best_iters={bi}",
        )

    # 4. Tweedie regression (variance_power=1.5)
    if not (OOF_DIR / "lgb_tweedie_all.parquet").exists():
        oof, te, tf, bi, sec = _train_lgb_pointwise(
            "lgb_tweedie_all", "tweedie",
            dict(
                objective="tweedie", tweedie_variance_power=1.5, metric="tweedie",
                learning_rate=0.04, num_leaves=63, min_child_samples=150,
                colsample_bytree=0.7, subsample=0.8, subsample_freq=1,
                reg_alpha=1.0, reg_lambda=10.0, cat_smooth=100.0, cat_l2=50.0,
                n_estimators=2500, random_state=SEED + 3, n_jobs=N_THREADS, verbose=-1,
            ),
            y_raw.astype(np.float32), train_meta, test_meta, X_tr, X_te,
        )
        df_ev = train_meta.assign(lgb_tweedie_all=oof, lgb_xendcg_v1=_load_oof("lgb_xendcg_v1"))
        res = evaluate_oof(df_ev, "lgb_tweedie_all")
        comp = paired_comparison(df_ev, "lgb_xendcg_v1", "lgb_tweedie_all")
        d34_comp = paired_comparison(df_ev.loc[days >= 3], "lgb_xendcg_v1", "lgb_tweedie_all")
        _log_p2(
            "Exp 08d", "LightGBM Tweedie (p=1.5) на всех 3.24M строках",
            "Прямая регрессия E[target|x] с Tweedie-распределением для разреженного нуля + положительных весов {1, 3}.",
            res, comp=comp, comp_base="lgb_xendcg_v1", d34_comp=d34_comp,
            top_features=tf, extra=f"Время={sec:.1f}s, best_iters={bi}",
        )

    # 5. Явная байесовская декомпозиция: p_action + alpha * p_contact
    p_act_oof = _load_oof("lgb_bin_action_all")
    p_cnt_oof = _load_oof("lgb_bin_contact_all")
    p_act_te = _load_pred("lgb_bin_action_all")
    p_cnt_te = _load_pred("lgb_bin_contact_all")

    alpha_results = []
    best_alpha, best_alpha_score = 2.0, -1.0
    for alpha in [0.0, 1.0, 2.0, 3.0, 5.0]:
        sc = p_act_oof + alpha * p_cnt_oof
        r = evaluate_oof(train_meta.assign(s=sc), "s")
        alpha_results.append((alpha, r["ndcg10"], _d34_mean(r), r["contact_ndcg10"]))
        print(f"  [Bayes decomp alpha={alpha}] LODO5={r['ndcg10']:.6f}, d34={_d34_mean(r):.6f}, contact={r['contact_ndcg10']:.6f}")
        if r["ndcg10"] > best_alpha_score:
            best_alpha_score = r["ndcg10"]
            best_alpha = alpha

    oof_bayes = p_act_oof + best_alpha * p_cnt_oof
    te_bayes = p_act_te + best_alpha * p_cnt_te
    _save_preds("lgb_bayes_decomp_all", train_meta, oof_bayes, test_meta, te_bayes)
    df_ev = train_meta.assign(lgb_bayes_decomp_all=oof_bayes, lgb_xendcg_v1=_load_oof("lgb_xendcg_v1"))
    res_b = evaluate_oof(df_ev, "lgb_bayes_decomp_all")
    comp_b = paired_comparison(df_ev, "lgb_xendcg_v1", "lgb_bayes_decomp_all")
    d34_comp_b = paired_comparison(df_ev.loc[days >= 3], "lgb_xendcg_v1", "lgb_bayes_decomp_all")
    _log_p2(
        "Exp 08e", f"Байесовская декомпозиция P(action) + {best_alpha}*P(contact) (все 3.24M строк)",
        "Комбинация вероятностей действия и контакта с проверкой теоретического alpha=2 (P1+3*P3) и сетки.",
        res_b, comp=comp_b, comp_base="lgb_xendcg_v1", d34_comp=d34_comp_b,
        extra="Сетка alpha: " + ", ".join(f"a={a}:{s:.6f}(d34={d34:.6f})" for a, s, d34, _ in alpha_results),
    )

    # 6. Проверка ортогональности: v1 equal_5 LTR + лучшие all-rows pointwise
    sids_tr = train_meta["search_id"].to_numpy()
    sids_te = test_meta["search_id"].to_numpy()
    ltr_names = ["lgb_lambdarank_v1", "lgb_xendcg_v1", "cb_yetirank_v1", "cb_querysoftmax_v1", "xgb_ndcg_v1"]
    eq5_oof = np.mean([_ws_zscore(sids_tr, _load_oof(m)) for m in ltr_names], axis=0)
    eq5_te = np.mean([_ws_zscore(sids_te, _load_pred(m)) for m in ltr_names], axis=0)

    pw_names = ["lgb_bayes_decomp_all", "lgb_multiclass_all", "lgb_tweedie_all"]
    pw_oof = np.mean([_ws_zscore(sids_tr, _load_oof(m)) for m in pw_names], axis=0)
    pw_te = np.mean([_ws_zscore(sids_te, _load_pred(m)) for m in pw_names], axis=0)

    for w_pw in [0.20, 0.25, 0.30, 0.35]:
        mix_oof = (1.0 - w_pw) * _ws_zscore(sids_tr, eq5_oof) + w_pw * _ws_zscore(sids_tr, pw_oof)
        r = evaluate_oof(train_meta.assign(s=mix_oof), "s")
        print(f"  [Orthogonality blend w_pw={w_pw:.2f}] LODO5={r['ndcg10']:.6f}, d34={_d34_mean(r):.6f}, d4={r['by_day'][4]:.6f}, contact={r['contact_ndcg10']:.6f}")

    # Фиксируем 0.75 * LTR_eq5 + 0.25 * Pointwise_all (равные простые веса без подгонки)
    mix25_oof = 0.75 * _ws_zscore(sids_tr, eq5_oof) + 0.25 * _ws_zscore(sids_tr, pw_oof)
    mix25_te = 0.75 * _ws_zscore(sids_te, eq5_te) + 0.25 * _ws_zscore(sids_te, pw_te)
    _save_preds("blend_v1_plus_pw25", train_meta, mix25_oof, test_meta, mix25_te)
    df_mix = train_meta.assign(eq5=eq5_oof, mix25=mix25_oof)
    res_m = evaluate_oof(df_mix, "mix25")
    comp_m = paired_comparison(df_mix, "eq5", "mix25")
    d34_comp_m = paired_comparison(df_mix.loc[days >= 3], "eq5", "mix25")
    _log_p2(
        "Exp 08f", "Проверка ортогональности: 0.75 * LTR(equal_5) + 0.25 * AllRows_Pointwise",
        "Добавляем к ансамблю LTR-моделей сигнал pointwise-моделей, обученных на всех 3.24M строках (включая нулевые выдачи).",
        res_m, comp=comp_m, comp_base="equal_5", d34_comp=d34_comp_m,
    )


if __name__ == "__main__":
    main()

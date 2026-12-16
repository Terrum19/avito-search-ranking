"""Exp 12: Slice-Aware Nested LODO5 ансамблирование v3 Zoo + упаковка Попытки #5."""
from __future__ import annotations

import json
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import polars as pl

from .config import CACHE_DIR, OOF_DIR, PRED_DIR
from .data import load_test, load_train
from .exp08_pointwise import _d34_mean, _log_p2
from .exp10_f2plus import _build_sub02_zscore
from .metrics import evaluate_oof, paired_comparison
from .submit import make_submission
from .train_eval import _load_oof, _load_pred, _ws_zscore

BASE_V3_MODELS = [
    "lgb_xendcg_v3_f2plus",
    "lgb_xendcg_v3_f2plus_w34",
    "lgb_lambdarank_v3_w34",
    "lgb_xendcg_v3_deep",
    "xgb_ndcg_v3_w34",
    "lgb_bayes_v3_all",
]
V3_MODELS = (
    BASE_V3_MODELS[:5] + ["cb_yetirank_v3"] + BASE_V3_MODELS[5:]
    if (OOF_DIR / "cb_yetirank_v3.parquet").exists()
    else BASE_V3_MODELS
)


def _ws_pct_norm(search_ids: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Ранговая нормализация внутри выдачи в [0, 1] (выше = лучше)."""
    pl_df = pl.DataFrame({"search_id": search_ids, "s": scores.astype(np.float64)})
    n_s = pl.len().over("search_id")
    rk = pl.col("s").rank(method="average", descending=False).over("search_id")
    res = pl_df.select(
        pl.when(n_s > 1).then((rk - 1.0) / (n_s - 1.0)).otherwise(0.5)
    ).to_numpy()
    return res[:, 0].astype(np.float64)


class FastActiveNDCG:
    """Быстрый точный расчёт NDCG@10 (вкл. тай-брейк по item_id asc) для пачки активных выдач."""

    def __init__(self, df_meta_active: pd.DataFrame):
        # df_meta_active должен быть отсортирован по ["search_id", "item_id"]
        sizes = df_meta_active.groupby("search_id", sort=False).size().to_numpy()
        n_q = len(sizes)
        max_k = int(sizes.max())
        self.n_q = n_q
        self.max_k = max_k
        self.row_starts = np.zeros(n_q, dtype=np.int64)
        self.row_starts[1:] = np.cumsum(sizes[:-1])
        self.sizes = sizes

        # Матрица масок и таргетов (N_q, max_k)
        q_idx = np.repeat(np.arange(n_q, dtype=np.int64), sizes)
        col_idx = np.concatenate([np.arange(k, dtype=np.int64) for k in sizes])
        self.q_idx = q_idx
        self.col_idx = col_idx

        self.target_mat = np.zeros((n_q, max_k), dtype=np.float64)
        self.target_mat[q_idx, col_idx] = df_meta_active["target"].to_numpy(dtype=np.float64)
        self.disc = 1.0 / np.log2(np.arange(1, 11, dtype=np.float64) + 1.0)

        # Ideal DCG@10
        ideal_sorted = -np.sort(-self.target_mat, axis=1)[:, :10]
        self.ideal_dcg = (ideal_sorted * self.disc).sum(axis=1)
        self.day_q = df_meta_active.groupby("search_id", sort=False)["day"].first().to_numpy()

    def ndcg_per_query(self, scores_active: np.ndarray) -> np.ndarray:
        score_mat = np.full((self.n_q, self.max_k), -1e18, dtype=np.float64)
        score_mat[self.q_idx, self.col_idx] = scores_active
        order = np.argsort(-score_mat, axis=1, kind="stable")[:, :10]
        rel_top10 = np.take_along_axis(self.target_mat, order, axis=1)
        dcg = (rel_top10 * self.disc).sum(axis=1)
        return dcg / self.ideal_dcg


    def ndcg_per_query_masked(self, S_active: np.ndarray, w: np.ndarray, q_mask: np.ndarray) -> np.ndarray:
        sub_q_ids = np.flatnonzero(q_mask)
        row_m = q_mask[self.q_idx]
        # Локальная индексация подмножества выдач
        local_q = np.searchsorted(sub_q_ids, self.q_idx[row_m])
        local_c = self.col_idx[row_m]
        score_mat = np.full((len(sub_q_ids), self.max_k), -1e18, dtype=np.float64)
        score_mat[local_q, local_c] = S_active[row_m] @ w
        order = np.argsort(-score_mat, axis=1, kind="stable")[:, :10]
        rel_top10 = np.take_along_axis(self.target_mat[sub_q_ids], order, axis=1)
        dcg = (rel_top10 * self.disc).sum(axis=1)
        return dcg / self.ideal_dcg[sub_q_ids]


def _optimize_simplex(
    S: np.ndarray,
    evaluator: FastActiveNDCG,
    q_mask: np.ndarray,
    q_weights: np.ndarray,
    l2_reg: float = 0.002,
    n_random: int = 80,
    seed: int = 42,
) -> np.ndarray:
    """Быстро оптимизирует веса w >= 0, sum(w)=1 на подмножестве выдач с L2-регуляризацией к равномерным."""
    m = S.shape[1]
    u = np.full(m, 1.0 / m, dtype=np.float64)
    qw = q_weights[q_mask]
    qw = qw / (qw.sum() + 1e-12)

    sub_q_ids = np.flatnonzero(q_mask)
    row_m = q_mask[evaluator.q_idx]
    local_q = np.searchsorted(sub_q_ids, evaluator.q_idx[row_m])
    local_c = evaluator.col_idx[row_m]
    S_sub = S[row_m]
    t_sub = evaluator.target_mat[sub_q_ids]
    idcg_sub = evaluator.ideal_dcg[sub_q_ids]
    n_sub = len(sub_q_ids)
    score_mat = np.full((n_sub, evaluator.max_k), -1e18, dtype=np.float64)

    def _obj(w: np.ndarray) -> float:
        score_mat[local_q, local_c] = S_sub @ w
        order = np.argsort(-score_mat, axis=1, kind="stable")[:, :10]
        rel_top10 = np.take_along_axis(t_sub, order, axis=1)
        nd = (rel_top10 * evaluator.disc).sum(axis=1) / idcg_sub
        mean_nd = float((nd * qw).sum())
        pen = l2_reg * float(np.sum((w - u) ** 2))
        return mean_nd - pen

    best_w = u.copy()
    best_val = _obj(best_w)

    rng = np.random.default_rng(seed)
    cands = [u] + [np.eye(m)[i] for i in range(m)]
    for _ in range(n_random):
        cands.append(rng.dirichlet(np.ones(m) * 1.5))
    for w in cands:
        val = _obj(w)
        if val > best_val:
            best_val = val
            best_w = w.copy()

    # Ограниченный координатный спуск по симплексу
    for step in [0.08, 0.03]:
        for _ in range(2):
            improved = False
            for i in range(m):
                for j in range(m):
                    if i == j or best_w[j] < 1e-9:
                        continue
                    delta = min(step, best_w[j])
                    w_try = best_w.copy()
                    w_try[i] += delta
                    w_try[j] -= delta
                    val = _obj(w_try)
                    if val > best_val + 1e-9:
                        best_val = val
                        best_w = w_try
                        improved = True
            if not improved:
                break
    return best_w


def _fast_eval_and_print(
    label: str,
    fast_eval: FastActiveNDCG,
    act_row_mask: np.ndarray,
    act_has_next: np.ndarray,
    scores: np.ndarray,
) -> Tuple[float, float, float, float, float]:
    nd = fast_eval.ndcg_per_query(scores[act_row_mask])
    d34_m = fast_eval.day_q >= 3
    lodo = float(nd.mean())
    d34 = float(nd[d34_m].mean())
    sa = float(nd[d34_m & (~act_has_next)].mean())
    sb = float(nd[d34_m & act_has_next].mean())
    tw = 0.603 * sa + 0.397 * sb
    print(
        f"  {label:38s} | LODO5={lodo:.6f} | d3+d4={d34:.6f} | "
        f"SliceA={sa:.6f} | SliceB={sb:.6f} | TestW_d34={tw:.6f}",
        flush=True,
    )
    return lodo, d34, sa, sb, tw


def main():
    t0 = time.time()
    train_meta = load_train(["search_id", "item_id", "day", "pctr", "target"])
    test_meta = load_test(["search_id", "item_id", "day", "pctr"])
    has_next_tr = (
        pd.read_parquet(CACHE_DIR / "group_f2plus_train.parquet", columns=["search_frac_has_next"])["search_frac_has_next"]
        > 0
    ).to_numpy()
    has_next_te = (
        pd.read_parquet(CACHE_DIR / "group_f2plus_test.parquet", columns=["search_frac_has_next"])["search_frac_has_next"]
        > 0
    ).to_numpy()

    sids_tr = train_meta["search_id"].to_numpy()
    sids_te = test_meta["search_id"].to_numpy()
    days = train_meta["day"].to_numpy()

    # Загружаем и нормализуем все v3 модели + опциональный sub02 якорь
    z_tr_dict: Dict[str, np.ndarray] = {}
    z_te_dict: Dict[str, np.ndarray] = {}
    rk_tr_dict: Dict[str, np.ndarray] = {}
    for m in V3_MODELS:
        oof_m = _load_oof(m)
        te_m = _load_pred(m)
        z_tr_dict[m] = _ws_zscore(sids_tr, oof_m)
        z_te_dict[m] = _ws_zscore(sids_te, te_m)
        rk_tr_dict[m] = _ws_pct_norm(sids_tr, oof_m)

    z_sub02_tr = _build_sub02_zscore(sids_tr, is_oof=True)
    z_sub02_te = _build_sub02_zscore(sids_te, is_oof=False)

    # Проверка FastActiveNDCG против evaluate_oof
    s_max_t = train_meta.groupby("search_id", sort=False)["target"].transform("max").to_numpy()
    act_row_mask = s_max_t > 0
    df_act = train_meta.loc[act_row_mask, ["search_id", "item_id", "day", "target"]].copy()
    fast_eval = FastActiveNDCG(df_act)
    chk_fast = float(fast_eval.ndcg_per_query(z_tr_dict[V3_MODELS[0]][act_row_mask]).mean())
    chk_ref = evaluate_oof(train_meta.assign(sc=z_tr_dict[V3_MODELS[0]]), "sc")["ndcg10"]
    assert abs(chk_fast - chk_ref) < 1e-10, f"FastActiveNDCG mismatch: {chk_fast} vs {chk_ref}"
    print(f"\nFastActiveNDCG verified exact: {chk_fast:.8f} == {chk_ref:.8f}", flush=True)

    act_has_next = (
        pd.Series(has_next_tr[act_row_mask])
        .groupby(df_act["search_id"].to_numpy(), sort=False)
        .first()
        .to_numpy()
    )
    act_days = fast_eval.day_q

    print("\n=== Individual v3 Models Summary ===")
    for m in V3_MODELS:
        _fast_eval_and_print(m, fast_eval, act_row_mask, act_has_next, z_tr_dict[m])
    _fast_eval_and_print("v1_sub02_anchor", fast_eval, act_row_mask, act_has_next, z_sub02_tr)

    S_tr_v3 = np.column_stack([z_tr_dict[m] for m in V3_MODELS])
    S_te_v3 = np.column_stack([z_te_dict[m] for m in V3_MODELS])
    S_act_v3 = S_tr_v3[act_row_mask]

    S_tr_rk = np.column_stack([rk_tr_dict[m] for m in V3_MODELS])

    S_tr_a_anc = np.column_stack([z_tr_dict[m] for m in V3_MODELS] + [z_sub02_tr])
    S_te_a_anc = np.column_stack([z_te_dict[m] for m in V3_MODELS] + [z_sub02_te])
    S_act_a_anc = S_tr_a_anc[act_row_mask]

    # (a) Equal v3 z-score vs rank-pct
    eq_z_oof = S_tr_v3.mean(axis=1)
    eq_z_te = S_te_v3.mean(axis=1)
    eq_rk_oof = S_tr_rk.mean(axis=1)

    # (b) Global Nested LODO5 Simplex
    glob_oof = np.zeros(len(train_meta), dtype=np.float64)
    glob_ws = []
    # (c1) Slice-Aware без якоря sub02
    sl_oof = np.zeros(len(train_meta), dtype=np.float64)
    sl_wA, sl_wB = [], []
    # (c2) Slice-Aware С якорем sub02 на Slice A
    sla_oof = np.zeros(len(train_meta), dtype=np.float64)
    sla_wA = []
    # (d) Test-Regime-Weighted Slice-Aware (d3/d4 weight 3x на Slice B, без/с якорем на Slice A)
    trw_oof = np.zeros(len(train_meta), dtype=np.float64)
    trw_wA, trw_wB = [], []

    q_unif = np.ones(fast_eval.n_q, dtype=np.float64)
    q_w34 = np.where(act_days >= 3, 3.0, 1.0)

    for val_day in range(5):
        val_m = days == val_day
        q_tr_m = act_days != val_day

        w_g = _optimize_simplex(S_act_v3, fast_eval, q_tr_m, q_unif, l2_reg=0.002, seed=42 + val_day)
        glob_ws.append(w_g)
        glob_oof[val_m] = S_tr_v3[val_m] @ w_g

        w_a = _optimize_simplex(S_act_v3, fast_eval, q_tr_m & (~act_has_next), q_unif, l2_reg=0.003, seed=142 + val_day)
        w_b = _optimize_simplex(S_act_v3, fast_eval, q_tr_m & act_has_next, q_unif, l2_reg=0.003, seed=242 + val_day)
        sl_wA.append(w_a)
        sl_wB.append(w_b)
        sl_oof[val_m] = np.where(has_next_tr[val_m], S_tr_v3[val_m] @ w_b, S_tr_v3[val_m] @ w_a)

        w_a_anc = _optimize_simplex(S_act_a_anc, fast_eval, q_tr_m & (~act_has_next), q_unif, l2_reg=0.003, seed=342 + val_day)
        sla_wA.append(w_a_anc)
        sla_oof[val_m] = np.where(has_next_tr[val_m], S_tr_v3[val_m] @ w_b, S_tr_a_anc[val_m] @ w_a_anc)

        w_b_34 = _optimize_simplex(S_act_v3, fast_eval, q_tr_m & act_has_next, q_w34, l2_reg=0.003, seed=442 + val_day)
        trw_wB.append(w_b_34)
        print(f"  Fold day={val_day} simplex opt done ({time.time()-t0:.1f}s)", flush=True)
        # Выбираем для Slice A с якорем или без по вложенной проверке ниже; сначала сохраним оба варианта отдельно

    w_glob_mean = np.mean(glob_ws, axis=0)
    w_sl_a_mean = np.mean(sl_wA, axis=0)
    w_sl_b_mean = np.mean(sl_wB, axis=0)
    w_sla_a_mean = np.mean(sla_wA, axis=0)
    w_trw_b_mean = np.mean(trw_wB, axis=0)

    print("\n=== Normalization & Nested LODO5 Ensembles Comparison ===")
    _fast_eval_and_print("(a1) equal_7_v3_zscore", fast_eval, act_row_mask, act_has_next, eq_z_oof)
    _fast_eval_and_print("(a2) equal_7_v3_rank_pct", fast_eval, act_row_mask, act_has_next, eq_rk_oof)
    _fast_eval_and_print("(b) global_nested_v3", fast_eval, act_row_mask, act_has_next, glob_oof)
    _, _, sl_a_noanc, _, _ = _fast_eval_and_print("(c1) slice_aware_no_anchor", fast_eval, act_row_mask, act_has_next, sl_oof)
    _, _, sla_a_anc, _, _ = _fast_eval_and_print("(c2) slice_aware_with_sub02_anchor", fast_eval, act_row_mask, act_has_next, sla_oof)

    use_anchor_a = sla_a_anc > sl_a_noanc + 1e-5
    for val_day in range(5):
        val_m = days == val_day
        wa = sla_wA[val_day] if use_anchor_a else sl_wA[val_day]
        Sa = S_tr_a_anc[val_m] if use_anchor_a else S_tr_v3[val_m]
        trw_oof[val_m] = np.where(has_next_tr[val_m], S_tr_v3[val_m] @ trw_wB[val_day], Sa @ wa)

    _fast_eval_and_print(f"(d) test_regime_weighted (ancA={use_anchor_a})", fast_eval, act_row_mask, act_has_next, trw_oof)

    # Строим тестовые прогнозы из усреднённых фолдовых весов
    glob_te = S_te_v3 @ w_glob_mean
    sl_te = np.where(has_next_te, S_te_v3 @ w_sl_b_mean, S_te_v3 @ w_sl_a_mean)
    sla_te = np.where(has_next_te, S_te_v3 @ w_sl_b_mean, S_te_a_anc @ w_sla_a_mean)
    trw_te = np.where(
        has_next_te,
        S_te_v3 @ w_trw_b_mean,
        (S_te_a_anc @ w_sla_a_mean) if use_anchor_a else (S_te_v3 @ w_sl_a_mean),
    )

    print("\nMean Simplex Weights (v3 models):")
    print("  Models:", V3_MODELS)
    print("  Global:", np.round(w_glob_mean, 4).tolist())
    print("  SliceA (no anchor):", np.round(w_sl_a_mean, 4).tolist())
    print("  SliceA (+sub02):   ", np.round(w_sla_a_mean, 4).tolist())
    print("  SliceB (uniform):  ", np.round(w_sl_b_mean, 4).tolist())
    print("  SliceB (d34 w3x):  ", np.round(w_trw_b_mean, 4).tolist())

    # База Attempt #4 (Exp 10b)
    base_oof = z_tr_dict["lgb_xendcg_v3_f2plus_w34"]
    _, _, base_a, base_b, base_tw = _fast_eval_and_print("BASELINE Attempt#4 (10b)", fast_eval, act_row_mask, act_has_next, base_oof)

    n_m = len(V3_MODELS)
    u_w = [1.0 / n_m] * n_m
    weight_map = {
        "equal_7_v3_zscore": (False, u_w, u_w),
        "global_nested_v3": (False, w_glob_mean.tolist(), w_glob_mean.tolist()),
        "slice_aware_no_anchor": (False, w_sl_a_mean.tolist(), w_sl_b_mean.tolist()),
        "slice_aware_with_sub02_anchor": (True, w_sla_a_mean.tolist(), w_sl_b_mean.tolist()),
        "test_regime_weighted_slice": (
            bool(use_anchor_a),
            (w_sla_a_mean if use_anchor_a else w_sl_a_mean).tolist(),
            w_trw_b_mean.tolist(),
        ),
    }

    cands = [
        ("equal_7_v3_zscore", eq_z_oof, eq_z_te),
        ("global_nested_v3", glob_oof, glob_te),
        ("slice_aware_no_anchor", sl_oof, sl_te),
        ("slice_aware_with_sub02_anchor", sla_oof, sla_te),
        ("test_regime_weighted_slice", trw_oof, trw_te),
    ]

    valid = []
    for cname, coof, cte in cands:
        lodo, d34, sa, sb, tw = _fast_eval_and_print(f"CHECK {cname}", fast_eval, act_row_mask, act_has_next, coof)
        if sa > base_a and sb > base_b and tw > base_tw:
            valid.append((tw, lodo, cname, coof, cte, d34, sa, sb))

    if not valid:
        raise RuntimeError("No ensemble beat Attempt #4 on BOTH Slice A and Slice B!")

    valid.sort(key=lambda x: (x[0], x[1]), reverse=True)
    win_tw, win_lodo, win_name, win_oof, win_te, win_d34, win_sa, win_sb = valid[0]

    # Сохраняем тестовый прогноз и проверенные веса для exp13_full5_final.py
    pred_out = test_meta[["search_id", "item_id"]].copy()
    pred_out["score"] = win_te.astype(np.float64)
    pred_out.to_parquet(PRED_DIR / "exp12_lodo5_winner.parquet", index=False)

    win_anc, win_wa, win_wb = weight_map[win_name]
    weights_payload = {
        "winner_name": win_name,
        "models": V3_MODELS,
        "use_anchor_a": win_anc,
        "w_slice_a": win_wa,
        "w_slice_b": win_wb,
    }
    weights_path = CACHE_DIR / "exp12_blend_weights.json"
    weights_path.write_text(json.dumps(weights_payload, indent=2), encoding="utf-8")
    print(f"Saved winner preds & weights to {weights_path}")

    df_ev = train_meta.assign(winner=win_oof, base=base_oof)
    res_w = evaluate_oof(df_ev, "winner")
    comp_w = paired_comparison(df_ev, "base", "winner")
    d34_comp_w = paired_comparison(df_ev.loc[days >= 3], "base", "winner")

    _log_p2(
        "Exp 12",
        f"Slice-Aware Nested LODO5 Ансамбль v3 ({win_name})",
        "Раздельные симплекс-веса для Slice A (без next_day) и Slice B (с next_day) с L2-сжатием к равномерным.",
        res_w,
        comp=comp_w,
        comp_base="lgb_xendcg_v3_f2plus_w34",
        d34_comp=d34_comp_w,
        extra=(
            f"SliceA={win_sa:.6f} (vs {base_a:.6f}), SliceB={win_sb:.6f} (vs {base_b:.6f}), "
            f"TestW_d34={win_tw:.6f} (vs {base_tw:.6f}); время={time.time()-t0:.1f}s"
        ),
    )

    txt_path = make_submission(test_meta[["search_id", "item_id", "pctr"]].copy(), win_te, "sub05_v3_zoo_slice_blend")
    print(f"\nWINNER Attempt #5: {win_name} -> {txt_path}")


if __name__ == "__main__":
    main()

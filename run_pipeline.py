"""Воспроизводимый запуск обучения и формирования финального сабмита Avito Search Ranking."""
from __future__ import annotations

import argparse
import gc
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _run_module(mod: str, extra_args: list[str] | None = None):
    cmd = [sys.executable, "-u", "-m", mod]
    if extra_args:
        cmd.extend(extra_args)
    print(f"\n>>> RUN: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def _ensure_group_f2():
    from src.config import CACHE_DIR
    if (CACHE_DIR / "group_f2_train.parquet").exists() and (CACHE_DIR / "group_f2_test.parquet").exists():
        print("[SKIP] Group F2 already cached.")
        return
    import pandas as pd
    from src.data import load_test, load_train
    from src.features_v2 import build_group_f2

    tr_meta = load_train(["search_id", "item_id", "day", "pctr", "query"])
    gb_tr = pd.read_parquet(CACHE_DIR / "group_b_train.parquet", columns=["pctr_ws_pct_rank", "search_size"])
    build_group_f2(tr_meta, gb_tr, "train")
    del tr_meta, gb_tr
    gc.collect()

    te_meta = load_test(["search_id", "item_id", "day", "pctr", "query"])
    gb_te = pd.read_parquet(CACHE_DIR / "group_b_test.parquet", columns=["pctr_ws_pct_rank", "search_size"])
    build_group_f2(te_meta, gb_te, "test")
    del te_meta, gb_te
    gc.collect()


def main():
    parser = argparse.ArgumentParser(description="Полный пайплайн Avito Search Ranking")
    parser.add_argument(
        "--final-only",
        action="store_true",
        help="Только генерация признаков и финальный 5-дневный ретрейн (требует сохранённых весов в cache/).",
    )
    args = parser.parse_args()

    # 1. Данные и признаки
    _run_module("src.prepare_parquet")
    _run_module("src.build_features")
    _ensure_group_f2()
    _run_module("src.features_f2plus")

    if not args.final_only:
        # 2. Базовые модели v1 (для истории и калибровки) + v2/v3 LODO5
        _run_module("src.train_eval", ["--exp", "all"])
        _run_module("src.exp08_pointwise")
        _run_module("src.exp09_ablate_v2")
        _run_module("src.exp10_f2plus")
        _run_module(
            "src.exp11_v3_zoo",
            [
                "--models",
                "lgb_lambdarank_v3_w34",
                "lgb_xendcg_v3_deep",
                "xgb_ndcg_v3_w34",
                "lgb_bin_action_v3_all",
                "lgb_bin_contact_v3_all",
                "cb_yetirank_v3",
            ],
        )
        _run_module("src.exp12_blend_v3")

    # 3. Финальный ретрейн на всех 5 днях (d0-d4) и упаковка сабмитов #6 и #7
    _run_module("src.exp13_full5_final", ["--bayes-alpha", "4.0"])


if __name__ == "__main__":
    main()

"""Сборка и кеширование групп признаков A, B, C, E."""
import time
from .data import load_train, load_test
from .features import (
    build_group_a_raw_clean,
    build_group_b_within_search,
    build_group_c_text_rich,
    build_group_e_oof_text,
)


def main():
    t0 = time.time()
    print("Загрузка train и test...")
    train = load_train()
    test = load_test()
    print(f"Загружено за {time.time() - t0:.1f}s: train={train.shape}, test={test.shape}")

    t1 = time.time()
    ga_tr = build_group_a_raw_clean(train, "train")
    ga_te = build_group_a_raw_clean(test, "test")
    print(f"Group A (raw_clean): {ga_tr.shape[1]} признаков за {time.time() - t1:.1f}s")

    t2 = time.time()
    gb_tr = build_group_b_within_search(train[["search_id", "item_id"]], ga_tr, "train")
    gb_te = build_group_b_within_search(test[["search_id", "item_id"]], ga_te, "test")
    print(f"Group B (within_search_core): {gb_tr.shape[1]} признаков за {time.time() - t2:.1f}s")

    t3 = time.time()
    gc_tr, gc_te = build_group_c_text_rich(
        train[["search_id", "query", "title"]],
        test[["search_id", "query", "title"]],
    )
    print(f"Group C (text_rich): {gc_tr.shape[1]} признаков за {time.time() - t3:.1f}s")

    t4 = time.time()
    ge_tr, ge_te = build_group_e_oof_text(
        train[["search_id", "day", "title", "target"]],
        test[["search_id", "title"]],
    )
    print(f"Group E (oof_text_linear): {ge_tr.shape[1]} признаков за {time.time() - t4:.1f}s")

    assert len(ga_tr) == len(train) and len(gb_tr) == len(train) and len(gc_tr) == len(train) and len(ge_tr) == len(train)
    assert len(ga_te) == len(test) and len(gb_te) == len(test) and len(gc_te) == len(test) and len(ge_te) == len(test)
    print(f"Все группы признаков готовы! Итого: {ga_tr.shape[1] + gb_tr.shape[1] + gc_tr.shape[1] + ge_tr.shape[1]} признаков (без D).")


if __name__ == "__main__":
    main()


"""Шаг 3б. Модель M2: эмбеддинги bge-m3 + логистическая регрессия.

Честное сравнение: M2 и «M1@40k» (та же TF-IDF-модель, но обученная на тех же 40 тыс.)
оцениваются на одной и той же подвыборке test (10 тыс.), на прайсах и на реестре.
Так видно, что даёт именно смена признаков (TF-IDF → эмбеддинги), а не размер данных.

Нужно: python coursework/embed_bge.py  (кеш эмбеддингов в data/emb)
Запуск:  python coursework/train_m2.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DATA, MODELS, PROCESSED, RESULTS, SEED, evaluate, evaluate_allowed,  # noqa: E402
                    load_json, normalize, save_json)
from train_m1 import make_pipeline, proba_full  # noqa: E402

EMB = DATA / "emb"


def main():
    tr = pd.read_parquet(PROCESSED / "train_sub.parquet")
    te = pd.read_parquet(PROCESSED / "test_sub.parquet")
    for sub, full in ((tr, "train"), (te, "test")):  # подвыборки старого формата без столбца group
        if "group" not in sub.columns:
            sub["group"] = sub["norm"].map(pd.read_parquet(PROCESSED / f"{full}.parquet").set_index("norm")["group"])
    prices = pd.read_parquet(PROCESSED / "prices.parquet")
    registry = pd.read_parquet(PROCESSED / "registry.parquet")
    E = {k: np.load(EMB / f"{k}.npy") for k in ("train_sub", "test_sub", "prices", "registry")}

    classes = load_json(RESULTS / "metrics_m0_m1.json")["classes"]
    cidx = {c: i for i, c in enumerate(classes)}
    y_te = te["group"].map(cidx).to_numpy()
    reg_known = registry["group"].isin(cidx).to_numpy()
    y_reg = registry.loc[reg_known, "group"].map(cidx).to_numpy()
    allowed = [set(a.split("/")) for a in prices["allowed"]]
    report = {"train_n": len(tr), "test_n": len(te)}

    def full(model, X):
        return proba_full(model, X, classes, len(classes))

    # ---------------- M2: подбор C (эмбеддинги плотные, 1024 признака — lbfgs быстрый)
    best, grid = None, []
    n_val = len(tr) // 10
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(tr))
    vi, ti = perm[:n_val], perm[n_val:]
    for C in (1.0, 10.0, 100.0):
        t0 = time.time()
        m = LogisticRegression(C=C, max_iter=1000, random_state=SEED).fit(E["train_sub"][ti], tr["group"].iloc[ti])
        acc = float((m.predict(E["train_sub"][vi]) == tr["group"].iloc[vi].to_numpy()).mean())
        grid.append({"C": C, "val_accuracy": acc, "seconds": round(time.time() - t0)})
        print(f"M2 C={C}: val acc {acc:.4f}", flush=True)
        if best is None or acc > best[1]:
            best = (C, acc)
    report["M2_grid"] = grid

    t0 = time.time()
    m2 = LogisticRegression(C=best[0], max_iter=2000, random_state=SEED).fit(E["train_sub"], tr["group"])
    report["M2"] = {
        "C": best[0], "train_seconds": round(time.time() - t0),
        "test_sub": evaluate(full(m2, E["test_sub"]), y_te),
        "prices": evaluate_allowed(full(m2, E["prices"]), classes, allowed),
        "registry": evaluate(full(m2, E["registry"][reg_known]), y_reg),
    }
    print("M2 test_sub acc:", round(report["M2"]["test_sub"]["accuracy"]["value"], 4), flush=True)

    # ---------------- M1@40k: та же TF-IDF-модель на тех же 40 тыс.
    m1_c = load_json(RESULTS / "metrics_m0_m1.json")["M1"]["C"]
    t0 = time.time()
    m1s = make_pipeline(m1_c, max_iter=30).fit(tr["norm"], tr["group"])
    pr_norm = prices["text"].map(normalize)
    rg_norm = registry.loc[reg_known, "text"].map(normalize)
    report["M1_40k"] = {
        "C": m1_c, "train_seconds": round(time.time() - t0),
        "test_sub": evaluate(full(m1s, te["norm"]), y_te),
        "prices": evaluate_allowed(full(m1s, pr_norm), classes, allowed),
        "registry": evaluate(full(m1s, rg_norm), y_reg),
    }
    # и полная M1 (на 160 тыс.) на той же подвыборке test — для таблицы
    m1 = joblib.load(MODELS / "m1.joblib")["model"]
    report["M1_full_on_test_sub"] = evaluate(full(m1, te["norm"]), y_te)
    print("M1@40k test_sub acc:", round(report["M1_40k"]["test_sub"]["accuracy"]["value"], 4), flush=True)

    joblib.dump({"model": m2, "classes": classes}, MODELS / "m2.joblib", compress=3)
    np.savez_compressed(MODELS / "preds_m2.npz", test_sub=full(m2, E["test_sub"]),
                        prices=full(m2, E["prices"]), registry=full(m2, E["registry"][reg_known]),
                        y_test_sub=y_te, y_reg=y_reg)
    save_json(report, RESULTS / "metrics_m2.json")


if __name__ == "__main__":
    main()

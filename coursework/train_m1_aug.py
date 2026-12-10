"""M1+ : M1 с аугментацией коротких текстов (по итогам exp_domain_shift.py).

Обучающая выборка = все 160 тыс. полных деклараций + их копии, обрезанные до первых 8 слов
(320 тыс. строк). Короткие копии приближают обучение к коротким названиям в прайсах и реестре.
На 40 тыс. это дало +4,3 п.п. на реестре (значимо) без потерь на test.

Сохраняет: models/m1_aug.joblib, models/preds_m1_aug.npz, results/metrics_m1_aug.json.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODELS, PROCESSED, RESULTS, evaluate, evaluate_allowed, load_json, normalize, save_json  # noqa: E402
from train_m1 import make_pipeline, proba_full  # noqa: E402

K_WORDS = 8


def main():
    train = pd.read_parquet(PROCESSED / "train.parquet")
    test = pd.read_parquet(PROCESSED / "test.parquet")
    prices = pd.read_parquet(PROCESSED / "prices.parquet")
    registry = pd.read_parquet(PROCESSED / "registry.parquet")
    m = load_json(RESULTS / "metrics_m0_m1.json")
    classes, C = m["classes"], m["M1"]["C"]
    cidx = {c: i for i, c in enumerate(classes)}

    short = train["norm"].str.split().str[:K_WORDS].str.join(" ")
    X = pd.concat([train["norm"], short], ignore_index=True)
    y = pd.concat([train["group"], train["group"]], ignore_index=True)

    t0 = time.time()
    model = make_pipeline(C, max_iter=30).fit(X, y)
    secs = round(time.time() - t0)
    print(f"M1+ обучена за {secs} c на {len(X):,} строках", flush=True)

    y_test = test["group"].map(cidx).to_numpy()
    known = registry["group"].isin(cidx).to_numpy()
    y_reg = registry.loc[known, "group"].map(cidx).to_numpy()
    allowed = [set(a.split("/")) for a in prices["allowed"]]
    p_test = proba_full(model, test["norm"], classes, len(classes))
    p_prices = proba_full(model, prices["text"].map(normalize), classes, len(classes))
    p_reg = proba_full(model, registry.loc[known, "text"].map(normalize), classes, len(classes))
    report = {"C": C, "k_words": K_WORDS, "train_rows": int(len(X)), "train_seconds": secs,
              "test": evaluate(p_test, y_test),
              "prices": evaluate_allowed(p_prices, classes, allowed),
              "registry": evaluate(p_reg, y_reg)}
    print({k: round(v["accuracy"]["value"], 4) for k, v in report.items() if isinstance(v, dict)}, flush=True)

    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "classes": classes}, MODELS / "m1_aug.joblib", compress=3)
    np.savez_compressed(MODELS / "preds_m1_aug.npz", test=p_test, prices=p_prices, registry=p_reg,
                        y_test=y_test, y_reg=y_reg)
    save_json(report, RESULTS / "metrics_m1_aug.json")


if __name__ == "__main__":
    main()
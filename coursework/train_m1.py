"""Шаг 2. Модели M0 (самый частый класс) и M1 (TF-IDF + логистическая регрессия).

M1:
  признаки = TF-IDF по словам (1–2-граммы) ⊕ TF-IDF по буквосочетаниям внутри слов (3–5 символов).
    Буквосочетания помогают с опечатками, разными окончаниями и артикулами («вввгнг», «lga1700»).
  модель = многоклассовая логистическая регрессия (softmax), L2-регуляризация с силой 1/C.
  C подбирается на отложенных 10% train, затем модель обучается на всём train.

Оценка: test (40 тыс. деклараций), prices (272 позиции прайсов), registry (2 413 позиций реестра).
Сохраняет: models/m1.joblib, models/preds_*.npz (вероятности для анализа), results/metrics_m0_m1.json.

Запуск:  python coursework/train_m1.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (MODELS, PROCESSED, RESULTS, SEED, evaluate, evaluate_allowed,  # noqa: E402
                    normalize, save_json)

C_GRID = [3.0, 10.0, 30.0]


def make_pipeline(C: float, max_iter: int) -> Pipeline:
    features = FeatureUnion([
        ("words", TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2),
                                  min_df=2, max_features=300_000, sublinear_tf=True, dtype=np.float32)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                  min_df=3, max_features=300_000, sublinear_tf=True, dtype=np.float32)),
    ])
    clf = LogisticRegression(C=C, solver="saga", max_iter=max_iter, tol=1e-3, random_state=SEED)
    return Pipeline([("tfidf", features), ("clf", clf)])


def proba_full(model, X, classes: list[str], n_classes: int) -> np.ndarray:
    """Вероятности в порядке classes (модель знает только классы из train)."""
    p = model.predict_proba(X)
    idx = [classes.index(c) for c in model.classes_]
    out = np.zeros((p.shape[0], n_classes), dtype=np.float32)
    out[:, idx] = p
    return out


def main():
    train = pd.read_parquet(PROCESSED / "train.parquet")
    test = pd.read_parquet(PROCESSED / "test.parquet")
    prices = pd.read_parquet(PROCESSED / "prices.parquet")
    registry = pd.read_parquet(PROCESSED / "registry.parquet")
    prices["norm"] = prices["text"].map(normalize)
    registry["norm"] = registry["text"].map(normalize)

    classes = sorted(train["group"].unique())
    cidx = {c: i for i, c in enumerate(classes)}
    y_test = test["group"].map(cidx).to_numpy()
    reg_known = registry["group"].isin(cidx)
    y_reg = registry.loc[reg_known, "group"].map(cidx).to_numpy()
    allowed = [set(a.split("/")) for a in prices["allowed"]]
    report = {"classes": classes}

    # ---------------- M0: всегда самый частый класс; вероятности = доли классов в train
    prior = train["group"].value_counts(normalize=True).reindex(classes).fillna(0).to_numpy(np.float32)
    m0 = lambda n: np.tile(prior, (n, 1))  # noqa: E731
    report["M0"] = {
        "most_frequent": classes[int(prior.argmax())],
        "test": evaluate(m0(len(test)), y_test),
        "prices": evaluate_allowed(m0(len(prices)), classes, allowed),
        "registry": evaluate(m0(len(y_reg)), y_reg),
    }
    print("M0 test acc:", round(report["M0"]["test"]["accuracy"]["value"], 4))

    # ---------------- M1: подбор C на отложенных 10% train
    tr, val = train_test_split(train, test_size=0.1, random_state=SEED, stratify=train["group"])
    y_val = val["group"].map(cidx).to_numpy()
    grid = []
    for C in C_GRID:
        t0 = time.time()
        m = make_pipeline(C, max_iter=15).fit(tr["norm"], tr["group"])
        acc = float((proba_full(m, val["norm"], classes, len(classes)).argmax(1) == y_val).mean())
        grid.append({"C": C, "val_accuracy": acc, "seconds": round(time.time() - t0)})
        print(f"C={C}: val acc {acc:.4f} ({grid[-1]['seconds']} c)", flush=True)
    best_C = max(grid, key=lambda g: g["val_accuracy"])["C"]
    report["M1_grid"] = grid

    # ---------------- M1: финальная модель на всём train
    t0 = time.time()
    model = make_pipeline(best_C, max_iter=30).fit(train["norm"], train["group"])
    train_seconds = round(time.time() - t0)
    print(f"M1 обучена за {train_seconds} c, C={best_C}", flush=True)

    p_test = proba_full(model, test["norm"], classes, len(classes))
    p_prices = proba_full(model, prices["norm"], classes, len(classes))
    p_reg = proba_full(model, registry.loc[reg_known, "norm"], classes, len(classes))
    feats = model.named_steps["tfidf"]
    report["M1"] = {
        "C": best_C,
        "train_seconds": train_seconds,
        "n_features": int(sum(len(t.vocabulary_) for _, t in feats.transformer_list)),
        "test": evaluate(p_test, y_test),
        "prices": evaluate_allowed(p_prices, classes, allowed),
        "registry": evaluate(p_reg, y_reg),
        "registry_unknown_groups": int((~reg_known).sum()),
    }
    print("M1 test acc:", round(report["M1"]["test"]["accuracy"]["value"], 4),
          "prices acc:", round(report["M1"]["prices"]["accuracy"]["value"], 4),
          "registry acc:", round(report["M1"]["registry"]["accuracy"]["value"], 4))

    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "classes": classes}, MODELS / "m1.joblib", compress=3)
    np.savez_compressed(MODELS / "preds_m1.npz", test=p_test, prices=p_prices, registry=p_reg,
                        y_test=y_test, y_reg=y_reg)
    save_json(report, RESULTS / "metrics_m0_m1.json")


if __name__ == "__main__":
    main()

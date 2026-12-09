"""Эксперимент: можно ли дёшево уменьшить сдвиг распределения (декларации → прайсы/реестр).

Гипотеза: модель учится на длинных формальных декларациях (медиана 39 слов), а прайсы и реестр —
короткие названия. Если обучать на ОБРЕЗАННЫХ декларациях (первые k слов — обычно там название
товара), модель станет ближе к коротким текстам.

Варианты (все на одних и тех же 40 тыс. объектов train_sub, оценка на test_sub / прайсах / реестре):
  full     — полные тексты (= M1@40k);
  first15  — только первые 15 слов;
  first8   — только первые 8 слов;
  mix8     — полные + обрезанные до 8 слов (аугментация: 80 тыс. строк).
Результат: results/domain_shift.json и results/DOMAIN_SHIFT.md.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROCESSED, RESULTS, evaluate, evaluate_allowed, fmt_ci, load_json, normalize, save_json  # noqa: E402
from train_m1 import make_pipeline, proba_full  # noqa: E402


def first_words(s: pd.Series, k: int) -> pd.Series:
    return s.str.split().str[:k].str.join(" ")


def main():
    tr = pd.read_parquet(PROCESSED / "train_sub.parquet")
    te = pd.read_parquet(PROCESSED / "test_sub.parquet")
    for sub, full in ((tr, "train"), (te, "test")):
        if "group" not in sub.columns:
            sub["group"] = sub["norm"].map(pd.read_parquet(PROCESSED / f"{full}.parquet").set_index("norm")["group"])
    prices = pd.read_parquet(PROCESSED / "prices.parquet")
    registry = pd.read_parquet(PROCESSED / "registry.parquet")
    m = load_json(RESULTS / "metrics_m0_m1.json")
    classes, C = m["classes"], m["M1"]["C"]
    cidx = {c: i for i, c in enumerate(classes)}
    y_te = te["group"].map(cidx).to_numpy()
    known = registry["group"].isin(cidx).to_numpy()
    y_reg = registry.loc[known, "group"].map(cidx).to_numpy()
    allowed = [set(a.split("/")) for a in prices["allowed"]]
    pr_norm, rg_norm = prices["text"].map(normalize), registry.loc[known, "text"].map(normalize)

    variants = {
        "full": (tr["norm"], tr["group"]),
        "first15": (first_words(tr["norm"], 15), tr["group"]),
        "first8": (first_words(tr["norm"], 8), tr["group"]),
        "mix8": (pd.concat([tr["norm"], first_words(tr["norm"], 8)]), pd.concat([tr["group"], tr["group"]])),
    }
    report = {}
    for name, (X, y) in variants.items():
        t0 = time.time()
        model = make_pipeline(C, max_iter=30).fit(X, y)
        report[name] = {
            "train_rows": int(len(X)), "seconds": round(time.time() - t0),
            "test_sub": evaluate(proba_full(model, te["norm"], classes, len(classes)), y_te),
            "prices": evaluate_allowed(proba_full(model, pr_norm, classes, len(classes)), classes, allowed),
            "registry": evaluate(proba_full(model, rg_norm, classes, len(classes)), y_reg),
        }
        print(name, {k: round(v["accuracy"]["value"], 4) for k, v in report[name].items() if isinstance(v, dict)}, flush=True)
        save_json(report, RESULTS / "domain_shift.json")

    md = ["# Эксперимент: сдвиг распределения и обрезка текстов", "",
          "_Генерируется `coursework/exp_domain_shift.py`. Обучение на 40 тыс. (train_sub), C как у M1. Значения в %, ± — половина 95% бутстрэп-интервала._", "",
          "| Обучение на | строк | test (полные декларации) | прайсы | реестр |", "|---|---|---|---|---|"]
    labels = {"full": "полных текстах", "first15": "первых 15 словах", "first8": "первых 8 словах", "mix8": "полных + первых 8 словах"}
    for name, r in report.items():
        md.append(f"| {labels[name]} | {r['train_rows']:,} | {fmt_ci(r['test_sub']['accuracy'])} | "
                  f"{fmt_ci(r['prices']['accuracy'])} | {fmt_ci(r['registry']['accuracy'])} |")
    (RESULTS / "DOMAIN_SHIFT.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
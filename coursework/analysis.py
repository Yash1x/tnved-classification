"""Шаг 4. Анализ: таблица моделей, путаницы групп, кривая «охват ↔ точность», лучшие/худшие группы.

Читает results/metrics_*.json и models/preds_*.npz, пишет results/RESULTS.md и графики results/*.png.
Запуск:  python coursework/analysis.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (MODELS, PROCESSED, RESULTS, coverage_curve, fmt_ci, group_name,  # noqa: E402
                    load_json, save_json)


def per_class_f1(y_true, y_pred, n):
    rows = []
    for c in range(n):
        support = int((y_true == c).sum())
        if support == 0:
            continue
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = support - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / support
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        rows.append({"cls": c, "support": support, "precision": p, "recall": r, "f1": f1})
    return pd.DataFrame(rows)


def main():
    m = load_json(RESULTS / "metrics_m0_m1.json")
    classes = m["classes"]
    m2 = load_json(RESULTS / "metrics_m2.json") if (RESULTS / "metrics_m2.json").exists() else None
    stats = load_json(RESULTS / "data_stats.json")
    P = np.load(MODELS / "preds_m1.npz")
    test = pd.read_parquet(PROCESSED / "test.parquet")
    prices = pd.read_parquet(PROCESSED / "prices.parquet")
    y = P["y_test"]
    pred = P["test"].argmax(1)
    md = []

    # ---------------- данные
    md += ["# Результаты курсовой", "",
           "_Файл генерируется скриптом `coursework/analysis.py`, руками не править._", "",
           "## Данные", "",
           f"- строк в корпусе деклараций: {stats['raw_rows']:,}; уникальных описаний после чистки: {stats['unique_texts']:,}",
           f"- описаний с разными группами в разных декларациях (шум разметки): {stats['conflicting_texts']:,}",
           f"- подвыборка: {stats['sample_rows']:,} → train {stats['train_rows']:,} / test {stats['test_rows']:,}, групп: {stats['n_groups']}",
           f"- внешние наборы: прайсы {stats.get('prices_rows', '—')} позиций (разметка руками), "
           f"реестр {stats.get('registry_rows', '—')} позиций (группа из госкода)", ""]

    # ---------------- сравнение моделей
    def row(name, d, keys=("test", "prices", "registry")):
        cells = [name]
        for k in keys:
            mm = d[k]
            f1 = fmt_ci(mm["macro_f1"]) if "macro_f1" in mm else "—"
            cells += [fmt_ci(mm["accuracy"]), fmt_ci(mm["top3"]), f1]
        return "| " + " | ".join(cells) + " |"

    md += ["## Сравнение моделей (полный test 40 тыс.)", "",
           "Значения в %, ± — половина 95% бутстрэп-интервала. Прайсы: верно, если группа входит в допустимые.", "",
           "| Модель | test acc | test top-3 | test macro-F1 | прайсы acc | прайсы top-3 | — | реестр acc | реестр top-3 | реестр macro-F1 |",
           "|---|---|---|---|---|---|---|---|---|---|",
           row("M0 самый частый класс", m["M0"]),
           row("M1 TF-IDF + логрег", m["M1"]),
           *([row("M1+ (аугментация: + первые 8 слов)", load_json(RESULTS / "metrics_m1_aug.json"))]
             if (RESULTS / "metrics_m1_aug.json").exists() else []), "",
           f"M1: C = {m['M1']['C']}, признаков {m['M1']['n_features']:,}, обучение {m['M1']['train_seconds']} с. "
           f"Подбор C на отложенных 10% train: " + ", ".join(f"C={g['C']} → {g['val_accuracy']*100:.1f}%" for g in m["M1_grid"]), ""]

    if m2:
        k = ("test_sub", "prices", "registry")
        md += ["## M2: эмбеддинги bge-m3 + логрег (подвыборка)", "",
               f"Все модели в этой таблице оцениваются на одной подвыборке test ({m2['test_n']:,}); M2 и M1@40k обучены на одних и тех же {m2['train_n']:,} объектах.", "",
               "| Модель | test acc | test top-3 | test macro-F1 | прайсы acc | прайсы top-3 | — | реестр acc | реестр top-3 | реестр macro-F1 |",
               "|---|---|---|---|---|---|---|---|---|---|",
               row("M1@40k TF-IDF + логрег", m2["M1_40k"], k),
               row("M2 bge-m3 + логрег", m2["M2"], k), "",
               f"Полная M1 (160 тыс.) на этой же подвыборке test: accuracy {fmt_ci(m2['M1_full_on_test_sub']['accuracy'])}.", ""]

    # ---------------- графики данных: доли групп, длины текстов
    gc = pd.Series(stats["group_counts"]).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(gc.index, gc.values / gc.sum() * 100, color="#4a7ab8")
    ax.set_xlabel("Группа ТН ВЭД"); ax.set_ylabel("Доля, %")
    ax.set_title("Распределение групп в подвыборке 200 тыс. (по убыванию)")
    ax.tick_params(axis="x", labelsize=6, rotation=90)
    fig.tight_layout(); fig.savefig(RESULTS / "groups.png", dpi=150); plt.close(fig)
    lens = {"декларации (test)": test["text"].str.split().str.len(),
            "прайсы": prices["text"].str.split().str.len(),
            "реестр": pd.read_parquet(PROCESSED / "registry.parquet")["text"].str.split().str.len()}
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, ln in lens.items():
        ax.hist(ln.clip(upper=120), bins=40, alpha=0.5, density=True, label=f"{name}: медиана {ln.median():.0f}")
    ax.set_xlabel("Слов в описании (обрезано на 120)"); ax.set_ylabel("Плотность")
    ax.set_title("Длина описаний: декларации против прайсов и реестра"); ax.legend()
    fig.tight_layout(); fig.savefig(RESULTS / "text_lengths.png", dpi=150); plt.close(fig)
    md += ["![распределение групп](groups.png)", "", "![длины описаний](text_lengths.png)", ""]

    # ---------------- сдвиг распределения
    if (RESULTS / "vocab_shift.json").exists():
        vs = load_json(RESULTS / "vocab_shift.json")
        names = {"test": "test (декларации)", "prices": "прайсы", "registry": "реестр"}
        md += ["## Сдвиг распределения: чем прайсы и реестр отличаются от деклараций", "",
               "| Набор | слов (медиана) | слов вне словаря M1 | слов латиницей |", "|---|---|---|---|"]
        md += [f"| {names[k]} | {v['median_words']:.0f} | {v['oov_share']*100:.1f}% | {v['latin_token_share']*100:.1f}% |"
               for k, v in vs.items()]
        md.append("")
    if (RESULTS / "DOMAIN_SHIFT.md").exists():
        md += ["## Эксперимент: обрезка обучающих текстов (40 тыс., C как у M1)", ""]
        md += (RESULTS / "DOMAIN_SHIFT.md").read_text(encoding="utf-8").splitlines()[4:]
        md.append("")

    # ---------------- путаницы
    conf = Counter(zip(y[pred != y], pred[pred != y]))
    pair = Counter()
    for (a, b), n in conf.items():
        pair[tuple(sorted((classes[a], classes[b])))] += n
    md += ["## Самые частые путаницы групп (M1, test)", "",
           f"Всего ошибок: {(pred != y).sum():,} из {len(y):,}.", "",
           "| Пара | ошибок | правильная → предсказанная | пример описания |", "|---|---|---|---|"]
    conf_rows = []
    for (g1, g2), n in pair.most_common(10):
        i1, i2 = classes.index(g1), classes.index(g2)
        d12, d21 = conf.get((i1, i2), 0), conf.get((i2, i1), 0)
        a, b = (i1, i2) if d12 >= d21 else (i2, i1)
        ex = test["text"].to_numpy()[(y == a) & (pred == b)]
        example = ex[0][:140].replace("|", "/") + "…" if len(ex) else ""
        md.append(f"| {g1} ↔ {g2} | {n} | {classes[a]}→{classes[b]}: {max(d12, d21)}, обратно: {min(d12, d21)} | {example} |")
        conf_rows.append({"pair": [g1, g2], "errors": n, "examples": [e[:300] for e in ex[:3]]})
    md.append("")
    save_json(conf_rows, RESULTS / "confusions_m1.json")

    # ---------------- кривая охват ↔ точность
    allowed = [set(a.split("/")) for a in prices["allowed"]]
    curves = {
        "M1 test": coverage_curve(P["test"], (pred == y).astype(float)),
        "M1 прайсы": coverage_curve(P["prices"], np.array([classes[i] in a for i, a in zip(P["prices"].argmax(1), allowed)], float)),
        "M1 реестр": coverage_curve(P["registry"], (P["registry"].argmax(1) == P["y_reg"]).astype(float)),
    }
    if m2:
        Q = np.load(MODELS / "preds_m2.npz")
        curves["M2 test (подвыборка)"] = coverage_curve(Q["test_sub"], (Q["test_sub"].argmax(1) == Q["y_test_sub"]).astype(float))
    save_json(curves, RESULTS / "coverage_curves.json")

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for name, rows in curves.items():
        xs = [r["coverage"] for r in rows if r["n"] > 0]
        ys = [r["accuracy"] for r in rows if r["n"] > 0]
        ax.plot(xs, ys, marker="o", ms=3, label=name)
    for r in curves["M1 test"]:
        if r["threshold"] in (0.5, 0.7, 0.9):
            ax.annotate(f"порог {r['threshold']}", (r["coverage"], r["accuracy"]), textcoords="offset points", xytext=(5, -12), fontsize=8)
    ax.set_xlabel("Охват: доля товаров, классифицированных автоматически")
    ax.set_ylabel("Точность на этих товарах")
    ax.set_title("Отказ по порогу уверенности: охват ↔ точность")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "coverage_accuracy.png", dpi=150)

    md += ["## Отказ по порогу уверенности", "",
           "Модель отвечает сама, только если максимальная вероятность ≥ порога; остальное — человеку.", "",
           "![охват ↔ точность](coverage_accuracy.png)", "",
           "| Порог | " + " | ".join(f"{n}: охват / точность" for n in curves) + " |",
           "|---|" + "---|" * len(curves)]
    for t in (0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95):
        cells = []
        for rows in curves.values():
            r = next(r for r in rows if abs(r["threshold"] - t) < 1e-9)
            cells.append(f"{r['coverage']*100:.0f}% / {r['accuracy']*100:.1f}%" if r["n"] else "—")
        md.append(f"| {t} | " + " | ".join(cells) + " |")
    md.append("")

    # ---------------- лучшие / худшие группы
    pc = per_class_f1(y, pred, len(classes))
    pc["group"] = pc["cls"].map(lambda c: classes[c])
    big = pc[pc["support"] >= 30]
    md += ["## Группы: где модель сильна и где слаба (M1, test, группы с ≥ 30 примерами)", "",
           "| | группа | название | примеров | F1 |", "|---|---|---|---|---|"]
    for label, part in (("лучшие", big.nlargest(5, "f1")), ("худшие", big.nsmallest(5, "f1"))):
        for _, r in part.iterrows():
            md.append(f"| {label} | {r['group']} | {group_name(r['group'])} | {r['support']} | {r['f1']*100:.1f} |")
    md.append("")
    pc.to_csv(RESULTS / "per_class_m1.csv", index=False)

    (RESULTS / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    print("results/RESULTS.md готов")


if __name__ == "__main__":
    main()

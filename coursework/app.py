"""Демо курсовой: классификация товара по ТН ВЭД (группа, 2 знака).

Вводишь название товара → топ-5 групп с вероятностями → подсветка слов, которые повлияли на ответ.

Как считается подсветка (модель M1 — линейная):
  логит класса k:  z_k = b_k + Σ_j x_j · w_kj,   вероятности = softmax(z).
  softmax не меняется, если ко всем z_k прибавить одно и то же, поэтому из весов признака j
  вычитаем среднее по классам:  w̃_kj = w_kj − mean_k(w_kj). Вероятности те же, а вклад
  x_j · w̃_kj показывает, насколько признак толкает именно к классу k по сравнению с остальными.
  Вклады словосочетаний делим поровну между словами, вклады буквосочетаний суммируем по слову.

Запуск:  streamlit run coursework/app.py
"""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODELS, RESULTS, fmt_ci, group_name, load_json, normalize  # noqa: E402

EXAMPLES = [
    "Кабель ВВГнг-LS 3x2,5",
    "Ноутбук Lenovo IdeaPad 15.6",
    "Доска обрезная из сосны 50х150х6000",
    "Вино красное сухое 0,75 л",
    "Шины для легкового автомобиля 205/55 R16",
    "Кроссовки мужские кожаные",  # пример ошибки: 42 (кожа) вместо 64 (обувь)
]


# M1+ (аугментация короткими копиями) лучше на коротких названиях; если её нет — обычная M1
MODEL_FILE = "m1_aug.joblib" if (MODELS / "m1_aug.joblib").exists() else "m1.joblib"
METRICS_FILE = "metrics_m1_aug.json" if MODEL_FILE == "m1_aug.joblib" else "metrics_m0_m1.json"
MODEL_NAME = "M1+ (TF-IDF + логрег, аугментация)" if MODEL_FILE == "m1_aug.joblib" else "M1 (TF-IDF + логрег)"


@st.cache_resource
def load_model():
    bundle = joblib.load(MODELS / MODEL_FILE)
    model = bundle["model"]
    feats = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    vec_w = dict(feats.transformer_list)["words"]
    vec_c = dict(feats.transformer_list)["chars"]
    coef = clf.coef_.astype(np.float32)
    coef_c = coef - coef.mean(axis=0, keepdims=True)  # центрированные веса (см. docstring)
    return model, vec_w, vec_c, clf, coef_c


def contributions(text: str, cls_pos: int, vec_w, vec_c, coef_c):
    """Вклад каждого слова исходного текста в логит выбранного класса."""
    norm = normalize(text)
    n_w = len(vec_w.vocabulary_)
    xw = vec_w.transform([norm])
    xc = vec_c.transform([norm])
    w_inv = {i: t for t, i in vec_w.vocabulary_.items()}

    # слова: униграммы целиком, биграммы — пополам на каждое слово
    word_score: dict[str, float] = {}
    for j, v in zip(xw.indices, xw.data):
        contrib = float(v * coef_c[cls_pos, j])
        parts = w_inv[j].split(" ")
        for p in parts:
            word_score[p] = word_score.get(p, 0.0) + contrib / len(parts)
    char_contrib = {j: float(v * coef_c[cls_pos, n_w + j]) for j, v in zip(xc.indices, xc.data)}
    analyze_chars = vec_c.build_analyzer()
    analyze_words = vec_w.build_analyzer()

    tokens = re.findall(r"\S+", text)
    scores = []
    for tok in tokens:
        ntok = normalize(tok)
        s = sum(word_score.get(w, 0.0) for w in set(analyze_words(ntok)) if " " not in w)
        s += sum(char_contrib.get(vec_c.vocabulary_.get(g, -1), 0.0) for g in set(analyze_chars(ntok)))
        scores.append(s)
    return tokens, np.array(scores)


def render_highlight(tokens, scores) -> str:
    peak = float(np.abs(scores).max()) or 1.0
    spans = []
    for tok, s in zip(tokens, scores):
        a = min(abs(s) / peak, 1.0) * 0.85
        color = f"rgba(34,160,90,{a:.2f})" if s > 0 else f"rgba(220,60,60,{a:.2f})"
        spans.append(f'<span title="вклад {s:+.3f}" style="background:{color};padding:2px 4px;'
                     f'border-radius:4px;margin:1px;display:inline-block">{html.escape(tok)}</span>')
    return "<div style='line-height:2.1;font-size:1.05rem'>" + " ".join(spans) + "</div>"


def main():
    st.set_page_config(page_title="ТН ВЭД: классификация товаров", page_icon="📦", layout="wide")
    st.title("📦 Классификация товаров по ТН ВЭД")
    st.caption(f"Курсовая работа · Ярышев В. · {MODEL_NAME} · группа ТН ВЭД (2 знака)")

    if not (MODELS / MODEL_FILE).exists():
        st.error("Нет обученной модели: запусти `python coursework/train_m1.py`.")
        return
    model, vec_w, vec_c, clf, coef_c = load_model()

    with st.sidebar:
        st.header(MODEL_NAME)
        if (RESULTS / METRICS_FILE).exists() and (RESULTS / "metrics_m0_m1.json").exists():
            base = load_json(RESULTS / "metrics_m0_m1.json")
            m = load_json(RESULTS / METRICS_FILE)
            m = m["M1"] if "M1" in m else m
            st.markdown(
                f"**test (40 тыс. деклараций)**  \naccuracy {fmt_ci(m['test']['accuracy'])}%  \n"
                f"top-3 {fmt_ci(m['test']['top3'])}%  \nmacro-F1 {fmt_ci(m['test']['macro_f1'])}%\n\n"
                f"**прайсы (272)**  \naccuracy {fmt_ci(m['prices']['accuracy'])}%\n\n"
                f"**реестр (2 413)**  \naccuracy {fmt_ci(m['registry']['accuracy'])}%\n\n"
                f"**базовая M0** (всегда «{base['M0']['most_frequent']}»): {fmt_ci(base['M0']['test']['accuracy'])}%")
        threshold = st.slider("Порог уверенности для автоматического ответа", 0.0, 0.99, 0.7, 0.01,
                              help="Ниже порога товар уходит на проверку человеку")
        st.divider()
        st.caption("Зелёным — слова «за» выбранную группу, красным — «против». Наведи курсор на слово, чтобы увидеть вклад.")

    if "text" not in st.session_state:
        st.session_state.text = EXAMPLES[0]
    cols = st.columns(len(EXAMPLES))
    for col, ex in zip(cols, EXAMPLES):
        if col.button(ex[:28] + ("…" if len(ex) > 28 else ""), use_container_width=True):
            st.session_state.text = ex
    text = st.text_input("Название товара", key="text")
    if not text.strip():
        return

    proba = model.predict_proba([normalize(text)])[0]
    classes = list(clf.classes_)
    top = np.argsort(-proba)[:5]
    best = top[0]

    left, right = st.columns([1, 1.25])
    with left:
        st.subheader("Топ-5 групп")
        conf = float(proba[best])
        if conf >= threshold:
            st.success(f"Автоматически: группа **{classes[best]}** — {group_name(classes[best])} ({conf:.0%})")
        else:
            st.warning(f"Уверенность {conf:.0%} ниже порога {threshold:.0%} → на проверку человеку")
        df = pd.DataFrame({
            "группа": [classes[i] for i in top],
            "название": [group_name(classes[i]) for i in top],
            "вероятность": [float(proba[i]) for i in top],
        })
        st.dataframe(df, hide_index=True, use_container_width=True,
                     column_config={"вероятность": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1)})
    with right:
        st.subheader("Почему так")
        choice = st.radio("Объяснить группу", [classes[i] for i in top], horizontal=True,
                          format_func=lambda g: f"{g} · {proba[classes.index(g)]:.0%}")
        tokens, scores = contributions(text, classes.index(choice), vec_w, vec_c, coef_c)
        st.markdown(render_highlight(tokens, scores), unsafe_allow_html=True)
        order = np.argsort(-np.abs(scores))[:8]
        st.dataframe(pd.DataFrame({"слово": [tokens[i] for i in order], "вклад": [round(float(scores[i]), 3) for i in order]}),
                     hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()

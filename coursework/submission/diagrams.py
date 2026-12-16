"""Схемы для документации и презентации: архитектура, процесс обучения, алгоритм работы.
Запуск: python coursework/submission/diagrams.py  → PNG в coursework/submission/img/"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).parent / "img"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.family"] = "DejaVu Sans"

COL = {"data": "#DCEBFA", "proc": "#E7F5E1", "model": "#FFF1D6", "ui": "#F3E5F5", "dec": "#FDE2E1", "own": "#FFE0B2"}


def box(ax, x, y, w, h, text, kind="proc", fs=11, bold=False):
    shape = "round,pad=0.02,rounding_size=0.08"
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=shape, fc=COL[kind], ec="#555", lw=1.3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, wrap=True, fontweight="bold" if bold else "normal")


def diamond(ax, x, y, w, h, text, fs=11):
    ax.add_patch(plt.Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)], fc=COL["dec"], ec="#555", lw=1.3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs)


def arrow(ax, a, b, text=None, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, lw=1.4, color="#333",
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((a[0] + b[0]) / 2 + 0.08, (a[1] + b[1]) / 2, text, fontsize=10, color="#333")


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 1. Архитектура
fig, ax = canvas(16, 8.6)
ax.text(8, 8.25, "Архитектура системы", ha="center", fontsize=16, fontweight="bold")
box(ax, 2.2, 6.6, 3.6, 1.3, "Hugging Face\nf64k/tnved\n1 млн деклараций", "data")
box(ax, 2.2, 4.6, 3.6, 1.3, "Свои данные:\n272 позиции прайсов\n(ручная разметка)", "own")
box(ax, 2.2, 2.6, 3.6, 1.3, "Реестр:\n2 413 позиций\nс кодом от государства", "data")
box(ax, 6.6, 6.6, 3.4, 1.4, "prepare_data.py\nочистка, дубли,\nподвыборка, 80/20", "proc")
box(ax, 6.6, 4.3, 3.4, 1.3, "data/processed/*.parquet\ntrain · test · prices · registry", "data")
box(ax, 10.9, 6.6, 3.6, 1.4, "train_m1_aug.py\nTF-IDF + логистическая\nрегрессия (scikit-learn)", "model")
box(ax, 10.9, 4.3, 3.6, 1.3, "models/m1_aug.joblib\nвеса модели (≈200 МБ)", "model")
box(ax, 10.9, 2.1, 3.6, 1.3, "analysis.py\nметрики, бутстрэп,\nпутаницы, графики", "proc")
box(ax, 14.4, 6.6, 2.6, 1.4, "app.py\nStreamlit\n(фронт + бэк)", "ui")
box(ax, 14.4, 4.3, 2.6, 1.3, "Пользователь\n(браузер)", "ui")
box(ax, 6.6, 1.6, 3.4, 1.3, "Ollama + bge-m3\n(эмбеддинги для M2)", "model")
arrow(ax, (4.0, 6.6), (4.9, 6.6))
arrow(ax, (4.0, 4.6), (4.9, 4.45))
arrow(ax, (4.0, 2.6), (4.9, 4.1))
arrow(ax, (6.6, 5.9), (6.6, 4.95))
arrow(ax, (8.3, 4.5), (9.1, 6.2))
arrow(ax, (10.9, 5.9), (10.9, 4.95))
arrow(ax, (8.3, 4.1), (9.1, 2.4))
arrow(ax, (12.7, 4.4), (13.1, 6.1))
arrow(ax, (14.4, 5.9), (14.4, 4.95), "ответ")
arrow(ax, (13.6, 4.95), (13.6, 5.9), "название")
arrow(ax, (6.6, 2.25), (6.6, 3.65))
ax.text(0.4, 0.5, "■ данные   ■ свои данные   ■ обработка   ■ модель   ■ интерфейс", fontsize=10, color="#555")
save(fig, "architecture.png")

# 2. Процесс обучения (последовательность действий)
steps = [
    ("Скачать корпус деклараций\n(Hugging Face, 1 млн строк)", "data"),
    ("Очистка: код из 10 цифр, группа = 2 знака,\nнижний регистр, ё→е, лишние пробелы", "proc"),
    ("Удалить дубли (до разбиения!)\n994 805 уникальных; 612 конфликтов → большинство", "proc"),
    ("Подвыборка 200 тыс., разбиение 80/20\nстратифицированно по группам", "proc"),
    ("Подбор C на отложенных 10 %:\nC = 3 / 10 / 30 → выбрано 30", "model"),
    ("Обучение: TF-IDF (слова 1–2 + символы 3–5)\n+ логистическая регрессия (SAGA, 30 эпох)", "model"),
    ("Оценка: test 40 тыс. + свои прайсы 272 + реестр 2 413\naccuracy, top-3, macro-F1, бутстрэп-интервалы", "proc"),
    ("Анализ ошибок, сдвиг данных → аугментация\nкороткими копиями (M1+)", "proc"),
    ("Сохранить модель → Streamlit-приложение", "ui"),
]
fig, ax = canvas(9, 13.2)
ax.text(4.5, 12.85, "Процесс построения модели", ha="center", fontsize=16, fontweight="bold")
y = 11.9
for i, (t, k) in enumerate(steps):
    box(ax, 4.5, y, 8.2, 1.0, f"{i + 1}. {t}", k, fs=11)
    if i < len(steps) - 1:
        arrow(ax, (4.5, y - 0.5), (4.5, y - 0.85))
    y -= 1.35
save(fig, "training_pipeline.png")

# 3. Алгоритм работы (бизнес-процесс классификации)
fig, ax = canvas(11, 13)
ax.text(5.5, 12.65, "Алгоритм классификации товара", ha="center", fontsize=16, fontweight="bold")
box(ax, 5.5, 11.7, 6.4, 0.9, "Декларант вводит название товара\n«Кабель ВВГнг-LS 3x2,5»", "ui")
box(ax, 5.5, 10.4, 6.4, 0.9, "Нормализация: «кабель ввгнг-ls 3x2,5»", "proc")
box(ax, 5.5, 9.1, 6.4, 0.9, "TF-IDF: текст → вектор из 600 тыс. признаков\n(слова, пары слов, кусочки 3–5 букв)", "proc")
box(ax, 5.5, 7.8, 6.4, 0.9, "Логистическая регрессия: балл каждой из 96 групп\nsoftmax → вероятности (сумма 100 %)", "model")
diamond(ax, 5.5, 6.25, 4.6, 1.5, "max вероятность\n≥ порога τ?")
box(ax, 2.2, 4.5, 3.8, 1.1, "Да: группа ставится\nавтоматически", "proc")
box(ax, 8.8, 4.5, 3.8, 1.1, "Нет: на проверку\nдекларанту, показан топ-5", "dec")
box(ax, 5.5, 2.8, 7.0, 1.0, "Объяснение: вклад каждого слова\n(зелёное «за» группу, красное «против»)", "ui")
box(ax, 5.5, 1.4, 5.0, 0.9, "Решение по коду ТН ВЭД", "ui", bold=True)
for a, b in [((5.5, 11.25), (5.5, 10.85)), ((5.5, 9.95), (5.5, 9.55)), ((5.5, 8.65), (5.5, 8.25)), ((5.5, 7.35), (5.5, 7.0))]:
    arrow(ax, a, b)
arrow(ax, (3.2, 6.25), (2.2, 5.05), "да")
arrow(ax, (7.8, 6.25), (8.8, 5.05), "нет")
arrow(ax, (2.2, 3.95), (4.0, 3.3))
arrow(ax, (8.8, 3.95), (7.0, 3.3))
arrow(ax, (5.5, 2.3), (5.5, 1.85))
save(fig, "algorithm.png")
print("ok:", sorted(p.name for p in OUT.glob("*.png")))

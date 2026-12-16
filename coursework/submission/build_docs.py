"""Документация (docx, для Google Docs) и презентация (pptx) курсовой + QR-код на репозиторий.
Запуск: .docvenv\\Scripts\\python coursework\\submission\\build_docs.py"""
from pathlib import Path

import qrcode
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor
from pptx import Presentation
from pptx.dml.color import RGBColor as PRGB
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Emu, Inches
from pptx.util import Pt as PPt

HERE = Path(__file__).parent
IMG = HERE / "img"
RES = HERE.parent / "results"
REPO = "https://github.com/Yash1x/tnved-classification"
TOPIC = "Автоматическая классификация товаров по ТН ВЭД по текстовому описанию методами машинного обучения"
AUTHOR = "Ярышев Владимир"
TEACHER = "Ахметшин Динар"

# ---------------------------------------------------------------- общий контент
ANALOGS = [
    ("Альта-Софт: «Классификация по наименованию», «Подбор кода»",
     "статистика по базе деклараций: по слову предлагает вероятные коды", "платный (≈12 тыс. ₽), закрытый, не объясняет выбор"),
    ("WCO BACUDA (Всемирная таможенная организация)", "ИИ-модель рекомендует коды ГС по описанию с вероятностями",
     "международная ГС (6 знаков), английский язык"),
    ("Thomson Reuters ONESOURCE Global Classification", "коммерческий ИИ: подсказки кода с уровнем уверенности",
     "дорогой корпоративный продукт, не ТН ВЭД ЕАЭС"),
    ("Универсальные чат-боты (ChatGPT, GigaChat)", "отвечают кодом по описанию", "нет оценки качества, «галлюцинируют» коды"),
    ("Наша система", "открытая модель на 1 млн деклараций ЕАЭС, топ-5 с вероятностями, порог уверенности, объяснение по словам",
     "только 2 знака кода (группа)"),
]
TECH = [
    ("Язык", "Python 3.12"),
    ("Данные", "pandas, pyarrow (формат Parquet)"),
    ("Машинное обучение", "scikit-learn: TfidfVectorizer, LogisticRegression (SAGA); joblib — сохранение модели"),
    ("Нейросетевые эмбеддинги (сравнение)", "bge-m3 через Ollama (локально)"),
    ("Графики и схемы", "matplotlib"),
    ("Фронтенд", "Streamlit (веб-интерфейс на Python, в браузере)"),
    ("Бэкенд", "тот же Python-процесс Streamlit: загрузка модели, предсказание, объяснение"),
    ("Хранение кода", f"Git, GitHub: {REPO}"),
    ("Откуда данные", "Hugging Face: датасет f64k/tnved (1 млн деклараций); свои: 272 позиции прайсов (ручная разметка), реестр 2 413"),
]
DATA_TABLES = [
    ("train.parquet (160 000 строк)", "text — исходное описание; norm — нормализованный текст; group — группа ТН ВЭД (2 знака)"),
    ("test.parquet (40 000 строк)", "те же поля; модель их не видит при обучении"),
    ("prices.parquet (272 строки, свои данные)", "text — название из прайса; allowed — допустимые группы («84» или «84/85»)"),
    ("registry.parquet (2 413 строк)", "text — название из реестра; group — группа из кода, проставленного государством"),
    ("models/m1_aug.joblib", "обученная модель: словари TF-IDF (600 тыс. признаков) + матрица весов 96 × 600 тыс. + список групп"),
    ("results/*.json, *.png", "метрики с интервалами, путаницы групп, кривые «охват ↔ точность», графики"),
]
FEATURES = [
    "Ввести название товара (как в прайсе или декларации) и получить группу ТН ВЭД (2 знака) с вероятностью.",
    "Увидеть топ-5 вероятных групп с названиями — подсказка для декларанта в спорных случаях.",
    "Задать порог уверенности: выше порога — ответ «автоматически», ниже — «на проверку человеку».",
    "Понять, почему модель так решила: слова подсвечены (зелёное — «за» группу, красное — «против»), таблица вкладов.",
    "Нажать на готовые примеры (кабель, ноутбук, доска, вино, шины, кроссовки), не печатая.",
    "Посмотреть качество модели на тесте, своих прайсах и реестре прямо в интерфейсе.",
    "Работает локально, без интернета; пользователи — декларанты, логисты, отделы закупок и ВЭД.",
]
RESULTS = [
    ("Модель", "Тест (40 тыс.)", "Прайсы (272)", "Реестр (2 413)"),
    ("M0 — всегда «84»", "12,4 %", "39,7 %", "1,7 %"),
    ("M1 — TF-IDF + логрег", "94,9 ± 0,2 %", "71,7 ± 5,3 %", "48,4 ± 2,0 %"),
    ("M2 — bge-m3 + логрег*", "89,0 ± 0,6 %", "58,8 ± 6,1 %", "38,1 ± 1,9 %"),
    ("M1+ — M1 + короткие копии", "94,9 ± 0,2 %", "73,2 ± 5,2 %", "53,4 ± 2,0 %"),
]
STEPS = [
    "Скачали корпус таможенных деклараций f64k/tnved с Hugging Face (1 млн пар «описание → код ТН ВЭД»).",
    "Очистили: код из 10 цифр, группа = первые 2 знака; текст в нижний регистр, ё → е, лишние пробелы.",
    "Удалили дубли до разбиения (994 805 уникальных), 612 противоречивых описаний разрешили по большинству.",
    "Взяли 200 тыс. описаний и разбили 80/20 стратифицированно по группам: 160 тыс. обучение, 40 тыс. тест.",
    "Собрали свои данные: 272 позиции рабочих прайсов с ручной разметкой группы; реестр 2 413 позиций.",
    "Построили базовую модель M0 (самый частый класс) как точку отсчёта.",
    "Обучили M1: TF-IDF (слова 1–2 + символы 3–5) + логистическая регрессия; C подобран на отложенных 10 %.",
    "Обучили M2 на эмбеддингах bge-m3 и честно сравнили с M1 на одинаковых 40 тыс.",
    "Оценили accuracy, top-3, macro-F1 с бутстрэп-интервалами; разобрали путаницы групп (84↔85 и др.).",
    "Нашли сдвиг данных (прайсы короче и с латиницей) и добавили в обучение короткие копии текстов → M1+.",
    "Построили кривую «охват ↔ точность» для порога уверенности.",
    "Сделали Streamlit-приложение с топ-5, порогом и объяснением по словам; выложили код в GitHub.",
]


def make_qr():
    img = qrcode.make(REPO, box_size=10, border=2)
    path = IMG / "qr_repo.png"
    img.save(path)
    return path


# ---------------------------------------------------------------- DOCX
def build_docx(qr):
    d = Document()
    st = d.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(13)
    for s in d.sections:
        s.left_margin, s.right_margin = Cm(2.5), Cm(1.5)

    def h(text, lvl=1):
        d.add_heading(text, level=lvl)

    def p(text, bold=False):
        par = d.add_paragraph()
        r = par.add_run(text)
        r.bold = bold
        return par

    def bullets(items, numbered=False):
        for it in items:
            d.add_paragraph(it, style="List Number" if numbered else "List Bullet")

    def table(rows, header=True, widths=None):
        t = d.add_table(rows=len(rows), cols=len(rows[0]))
        t.style = "Table Grid"
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                cell = t.cell(i, j)
                cell.text = str(val)
                for par in cell.paragraphs:
                    for r in par.runs:
                        r.font.size = Pt(11)
                        r.bold = header and i == 0
        if widths:
            for row in t.rows:
                for j, w in enumerate(widths):
                    row.cells[j].width = Cm(w)
        d.add_paragraph()

    def pic(path, caption, width=16):
        if Path(path).exists():
            d.add_picture(str(path), width=Cm(width))
            d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            c = d.add_paragraph(caption)
            c.alignment = WD_ALIGN_PARAGRAPH.CENTER
            c.runs[0].italic = True

    t = d.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("Документация курсовой работы")
    r.bold, r.font.size = True, Pt(18)
    c = d.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = c.add_run(f"«{TOPIC}»\n{AUTHOR} · руководитель {TEACHER}")
    r.font.size = Pt(14)

    h("1. Тема и цель")
    p(f"Тема: {TOPIC}.")
    p("Цель: по названию товара (например, «Кабель ВВГнг-LS 3x2,5») автоматически определять группу ТН ВЭД "
      "(первые 2 знака кода, 96 групп) с вероятностью, а сомнительные позиции отдавать человеку на проверку.")

    h("2. Актуальность")
    p("Каждый товар, пересекающий таможенную границу ЕАЭС, получает код ТН ВЭД: от него зависят пошлины, запреты "
      "и требования к документам. Код подбирает декларант вручную по описанию товара. В прайс-листах поставщиков "
      "тысячи позиций — ручной подбор долгий, а ошибка ведёт к доначислению платежей и штрафам. Машинное обучение "
      "на массиве реальных деклараций позволяет подсказывать код за доли секунды и честно сообщать уверенность.")
    p("Выбор темы: задача из практики автора (обработка тендерных прайсов), есть открытые данные (1 млн деклараций) "
      "и собственные размеченные прайсы для проверки на реальных названиях.")

    h("3. Аналоги")
    table([("Решение", "Что делает", "Ограничения")] + ANALOGS, widths=[5, 6.5, 5])

    h("4. Используемые технологии и модели")
    table([("Что", "Чем")] + TECH, widths=[5, 12])
    p("Модели: M0 — самый частый класс (база для сравнения); M1 — TF-IDF + многоклассовая логистическая регрессия "
      "(основная, обучена нами с нуля); M2 — эмбеддинги нейросети bge-m3 (скачана готовой) + логистическая регрессия; "
      "M1+ — M1, обученная дополнительно на коротких копиях текстов (используется в приложении).")

    h("5. Данные и их структура")
    p("Базы данных (СУБД) в проекте нет: данные хранятся в файлах Parquet (табличный формат), модель — в файле joblib.")
    table([("Файл", "Поля / содержимое")] + DATA_TABLES, widths=[5.5, 11.5])
    p("Свои данные: 272 позиции из рабочих прайс-листов (серверы, ноутбуки, кабели и т.д.), группа размечена вручную; "
      "для спорных позиций допускается две группы («84/85»). Они показывают качество на настоящих коротких названиях.")
    pic(RES / "groups.png", "Распределение групп ТН ВЭД в данных", 15)

    h("6. Процедура работы (последовательность действий)")
    bullets(STEPS, numbered=True)
    pic(IMG / "training_pipeline.png", "Процесс построения модели", 12)

    h("7. Алгоритмы")
    p("TF-IDF. Текст превращается в вектор признаков: слова и пары слов, а также кусочки по 3–5 букв (устойчивы к "
      "опечаткам, окончаниям и артикулам). Вес признака = частота в тексте × редкость во всём корпусе "
      "(частые слова «для», «шт» весят мало). Всего 600 тыс. признаков.")
    p("Логистическая регрессия. У каждой из 96 групп свой вектор весов; балл группы = сумма «вес × значение признака». "
      "Функция softmax превращает баллы в вероятности (сумма 100 %). Обучение — подбор весов, при которых правильные "
      "группы обучающих примеров получают максимальную вероятность (минимизация кросс-энтропии с L2-регуляризацией, "
      "метод SAGA, 30 проходов). Параметр C = 30 подобран на отложенных 10 % обучающей выборки.")
    p("Отказ по порогу. Если максимальная вероятность ≥ τ — ответ автоматический, иначе — на проверку человеку.")
    p("Объяснение. Вклад слова в выбор группы = значение признака × его вес для группы (центрированный по группам), "
      "поэтому решение линейной модели прозрачно.")
    p("Оценка. Accuracy, top-3, macro-F1; 95 % доверительные интервалы бутстрэпом (1000 повторов).")
    pic(IMG / "algorithm.png", "Алгоритм классификации (бизнес-процесс)", 13)

    h("8. Архитектура и структура проекта")
    pic(IMG / "architecture.png", "Архитектура системы", 16.5)
    table([("Файл", "Назначение"),
           ("coursework/prepare_data.py", "скачивание, очистка, дубли, разбиение, свои прайсы и реестр"),
           ("coursework/train_m1.py", "модели M0 и M1, подбор C"),
           ("coursework/train_m1_aug.py", "модель M1+ (аугментация короткими копиями)"),
           ("coursework/embed_bge.py, train_m2.py", "эмбеддинги bge-m3 и модель M2"),
           ("coursework/analysis.py", "метрики, путаницы, кривые порога, графики → results/"),
           ("coursework/app.py", "Streamlit-приложение"),
           ("coursework/eda.ipynb", "исследование данных (ноутбук)"),
           ("coursework/common.py", "пути, нормализация, метрики, названия групп")], widths=[6, 11])

    h("9. Функциональные возможности")
    bullets(FEATURES)

    h("10. Результаты")
    table(RESULTS, widths=[5.5, 3.8, 3.8, 3.8])
    p("* M2 обучалась на 40 тыс. примеров; M1 на тех же 40 тыс. даёт 91,6 / 70,2 / 39,5 % — простая модель лучше "
      "нейросетевых эмбеддингов. Порог 0,9: модель сама отвечает на 87 % деклараций с точностью 99 %.")
    pic(RES / "coverage_accuracy.png", "Охват ↔ точность при разных порогах уверенности", 15)

    h("11. Демонстрация")
    for name, cap in [("app_cable.png", "Пример: кабель → группа 85 (электрооборудование)"),
                      ("app_server.png", "Пример: сервер из прайса → группа 84"),
                      ("app_error.png", "Пример ошибки: кроссовки → 42 (изделия из кожи), правильная 64 на втором месте")]:
        pic(IMG / name, cap, 16)
    p("Видео работы (≤ 30 с): coursework/submission/demo.mp4.")

    h("12. Запуск")
    p("git clone " + REPO)
    p("py -3.12 -m venv .venv; .venv\\Scripts\\pip install -r coursework\\requirements.txt")
    p("python coursework\\prepare_data.py; python coursework\\train_m1.py; python coursework\\train_m1_aug.py")
    p("streamlit run coursework\\app.py   → http://localhost:8501")

    h("13. Репозиторий")
    p(REPO)
    d.add_picture(str(qr), width=Cm(4.5))

    h("Литература")
    bullets([
        "Manning C., Raghavan P., Schütze H. Introduction to Information Retrieval. — Cambridge UP, 2008.",
        "Bishop C. Pattern Recognition and Machine Learning. — Springer, 2006.",
        "Defazio A., Bach F., Lacoste-Julien S. SAGA. — NeurIPS, 2014.",
        "Chen J. et al. BGE M3-Embedding. — arXiv:2402.03216, 2024.",
        "Pedregosa F. et al. Scikit-learn: Machine Learning in Python. — JMLR, 2011.",
        "Решение Совета ЕЭК от 14.09.2021 № 80 (ТН ВЭД ЕАЭС и ЕТТ ЕАЭС).",
    ], numbered=True)
    out = HERE / "Документация_курсовой_Ярышев.docx"
    d.save(out)
    return out


# ---------------------------------------------------------------- PPTX
BLUE = PRGB(0x1F, 0x4E, 0x79)
GREY = PRGB(0x40, 0x40, 0x40)


def build_pptx(qr):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    W, H = prs.slide_width, prs.slide_height
    blank = prs.slide_layouts[6]

    def slide(title):
        s = prs.slides.add_slide(blank)
        bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, Inches(1.0))
        bar.fill.solid()
        bar.fill.fore_color.rgb = BLUE
        bar.line.fill.background()
        tf = bar.text_frame
        tf.text = title
        tf.paragraphs[0].runs[0].font.size = PPt(30)
        tf.paragraphs[0].runs[0].font.bold = True
        tf.paragraphs[0].runs[0].font.color.rgb = PRGB(255, 255, 255)
        tf.margin_left = Inches(0.5)
        return s

    def text(s, items, x=0.6, y=1.3, w=12.1, h=5.8, size=20, bullet=True):
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        for i, it in enumerate(items):
            par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            par.text = ("• " if bullet else "") + it
            par.space_after = PPt(10)
            for r in par.runs:
                r.font.size = PPt(size)
                r.font.color.rgb = GREY
        return tb

    def image(s, path, x, y, w=None, h=None):
        if not Path(path).exists():
            return None
        kw = {}
        if w:
            kw["width"] = Inches(w)
        if h:
            kw["height"] = Inches(h)
        return s.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)

    def fit_image(s, path, x, y, maxw, maxh):
        from PIL import Image
        if not Path(path).exists():
            return
        iw, ih = Image.open(path).size
        k = min(maxw / iw, maxh / ih)
        w, h = iw * k, ih * k
        image(s, path, x + (maxw - w) / 2, y + (maxh - h) / 2, w=w)

    def table(s, rows, x, y, w, h, size=16):
        t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h)).table
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                c = t.cell(i, j)
                c.text = str(val)
                for par in c.text_frame.paragraphs:
                    for r in par.runs:
                        r.font.size = PPt(size)
                        r.font.bold = i == 0
        return t

    # 1. титул
    s = prs.slides.add_slide(blank)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = BLUE
    bg.line.fill.background()
    tb = s.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(11.7), Inches(4))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (t, sz, b) in enumerate([("Курсовая работа", 22, False), (TOPIC, 36, True), ("", 12, False),
                                    (f"Выполнил: {AUTHOR}", 22, False), (f"Руководитель: {TEACHER}", 22, False)]):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.text = t
        for r in par.runs:
            r.font.size, r.font.bold, r.font.color.rgb = PPt(sz), b, PRGB(255, 255, 255)

    s = slide("Актуальность")
    text(s, ["Каждый товар при ввозе/вывозе в ЕАЭС получает код ТН ВЭД: от него зависят пошлины, запреты, документы",
             "Код подбирают вручную; в прайсах поставщиков тысячи позиций — долго, ошибка = штрафы и доплаты",
             "Почему эта тема: задача из практики (тендерные прайсы), есть 1 млн реальных деклараций в открытом доступе",
             "Идея: модель подсказывает группу ТН ВЭД по названию товара, оценивает уверенность и объясняет решение",
             "Технологии: Python, scikit-learn (TF-IDF + логистическая регрессия), сравнение с нейросетью bge-m3, Streamlit"])

    s = slide("Аналоги")
    table(s, [("Решение", "Что делает", "Ограничения")] + ANALOGS, 0.5, 1.3, 12.3, 5.6, size=13)

    s = slide("Инструментарий")
    table(s, [("Что", "Чем")] + TECH, 0.5, 1.3, 12.3, 5.6, size=14)

    s = slide("Архитектура")
    fit_image(s, IMG / "architecture.png", 0.4, 1.15, 12.5, 6.2)

    s = slide("Структура данных (вместо БД — файлы)")
    table(s, [("Файл", "Поля / содержимое")] + DATA_TABLES, 0.5, 1.3, 12.3, 4.6, size=14)
    text(s, ["Свои данные: 272 позиции рабочих прайсов с ручной разметкой группы — проверка на реальных названиях"],
         y=6.3, h=0.8, size=16)

    s = slide("Процесс построения модели")
    fit_image(s, IMG / "training_pipeline.png", 0.4, 1.15, 5.4, 6.2)
    text(s, ["1 млн деклараций → очистка → без дублей 994 805",
             "Подвыборка 200 тыс.: 160 тыс. обучение / 40 тыс. тест",
             "TF-IDF: 600 тыс. признаков (слова + кусочки 3–5 букв)",
             "Логистическая регрессия: 96 групп, C = 30, SAGA",
             "Проверка: тест + свои прайсы + реестр, бутстрэп",
             "M1+: добавили короткие копии текстов (под прайсы)"], x=6.1, y=1.5, w=6.9, size=18)

    s = slide("Алгоритм работы (бизнес-процесс)")
    fit_image(s, IMG / "algorithm.png", 0.4, 1.15, 5.6, 6.2)
    text(s, ["Декларант вводит название товара",
             "Текст → вектор признаков TF-IDF",
             "Модель считает балл каждой из 96 групп → вероятности",
             "Уверенность ≥ порога → группа ставится автоматически",
             "Иначе → на проверку человеку с топ-5 вариантов",
             "Подсветка слов объясняет, почему выбрана группа"], x=6.3, y=1.5, w=6.7, size=18)

    s = slide("Функциональные возможности")
    text(s, FEATURES, size=18)

    s = slide("Результаты")
    table(s, RESULTS, 0.5, 1.3, 12.3, 3.2, size=18)
    text(s, ["* M2 (нейросеть bge-m3) обучена на 40 тыс.; M1 на тех же данных лучше: 91,6 / 70,2 / 39,5 %",
             "Top-3 на тесте 99 %: правильная группа почти всегда среди трёх подсказок",
             "Частые путаницы: 84 ↔ 85 (машины ↔ электроника), 73 ↔ 84 — спорные места номенклатуры"],
         y=4.8, h=2.4, size=16)

    s = slide("Порог уверенности: охват ↔ точность")
    fit_image(s, RES / "coverage_accuracy.png", 0.4, 1.15, 7.8, 6.2)
    text(s, ["Порог 0,9: модель сама отвечает на 87 % деклараций с точностью 99 %",
             "Прайсы: при пороге 0,5 охват 45 %, точность 91 %",
             "Сомнительное — человеку: модель «знает», когда не уверена"], x=8.4, y=1.6, w=4.6, size=17)

    s = slide("Демонстрация")
    video = HERE / "demo.mp4"
    poster = IMG / "app_cable.png"
    if video.exists() and poster.exists():
        from PIL import Image
        iw, ih = Image.open(poster).size
        maxw, maxh = 12.3, 6.1
        k = min(maxw / iw, maxh / ih)
        w, h = iw * k, ih * k
        s.shapes.add_movie(str(video), Inches(0.5 + (maxw - w) / 2), Inches(1.2), Inches(w), Inches(h),
                           poster_frame_image=str(poster), mime_type="video/mp4")
    else:
        fit_image(s, poster, 0.5, 1.2, 12.3, 6.1)

    s = slide("Демонстрация: объяснение и ошибка")
    fit_image(s, IMG / "app_server.png", 0.3, 1.15, 6.3, 6.2)
    fit_image(s, IMG / "app_error.png", 6.75, 1.15, 6.3, 6.2)

    s = slide("Выводы")
    text(s, ["Построены и сравнены 4 модели; лучшая — TF-IDF + логистическая регрессия (M1+)",
             "Тест: 94,9 % точность, 99 % в топ-3; свои прайсы — 73 %; реестр — 53 %",
             "Простая статистическая модель обошла нейросетевые эмбеддинги и объяснима",
             "Порог уверенности: автоматически 87 % позиций с точностью 99 %",
             "Дальше: 4 и 10 знаков кода, больше данных «в стиле прайсов»"], size=20)

    s = slide("Код и ссылка на проект")
    text(s, [REPO, "Запуск: streamlit run coursework/app.py → http://localhost:8501"], y=1.6, w=7.5, size=20, bullet=False)
    image(s, qr, 8.6, 1.5, w=4.0)

    out = HERE / "Презентация_курсовой_Ярышев.pptx"
    prs.save(out)
    return out


if __name__ == "__main__":
    qr = make_qr()
    print("docx:", build_docx(qr))
    print("pptx:", build_pptx(qr))

"""Шаг 1. Подготовка данных.

1. Скачивает корпус деклараций f64k/tnved (~1 млн строк «графа 31 → графа 33»).
2. Чистит: код — 10 цифр, группа = первые 2 знака; текст нормализуется.
3. Убирает дубли ДО разбиения (иначе одинаковые описания попадут и в train, и в test,
   и метрика будет завышена). Если у одного текста разные группы — берём самую частую
   и считаем, сколько таких конфликтов (это шум в разметке).
4. Берёт случайную подвыборку N (по умолчанию 200 000) и делит 80/20 стратифицированно.
5. Готовит два внешних набора из рабочего проекта:
   - prices: 272 позиции реальных прайсов, разметка руками (у части позиций 2 допустимые группы);
   - registry: 2 413 позиций реестра, группа из кода, проставленного государством.

Запуск:  python coursework/prepare_data.py [--n 200000] [--tender-dir ПУТЬ]
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROCESSED, RAW, RESULTS, SEED, normalize, save_json  # noqa: E402

DATA_URL = "https://huggingface.co/datasets/f64k/tnved/resolve/main/TNVED_1Mil_DclTovar200_22_12_2023.zip"
DEFAULT_TENDER = Path.home() / "AI-TenderProcessing" / "data" / "tnved_labels"


def download(url: str, dest: Path):
    if dest.exists():
        print(f"уже скачано: {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"качаю {url} ...")
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / total:6.1%}", end="", flush=True)
    print()
    tmp.rename(dest)


def load_declarations(zip_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        with z.open(name) as f:
            df = pd.read_csv(f, sep=";", dtype=str, encoding="utf-8", on_bad_lines="skip")
    df.columns = ["text", "code"]
    return df


def load_prices(tender_dir: Path) -> pd.DataFrame:
    items = json.loads((tender_dir / "sample_raw.json").read_text(encoding="utf-8"))
    labels = {}
    for tok in (tender_dir / "sample_labels.txt").read_text(encoding="utf-8").split():
        num, groups = tok.split(":")
        labels[int(num)] = groups
    rows = []
    for i, item in enumerate(items, start=1):
        if i in labels:  # номер в разметке — порядковый номер позиции, с 1
            rows.append({"text": item["name"], "allowed": labels[i]})
    return pd.DataFrame(rows)


def load_registry(tender_dir: Path) -> pd.DataFrame:
    data = json.loads((tender_dir / "registry_eval.json").read_text(encoding="utf-8"))
    return pd.DataFrame([{"text": it["name"], "group": it["chapter"]} for it in data["items"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200_000, help="размер подвыборки")
    ap.add_argument("--tender-dir", type=Path, default=DEFAULT_TENDER)
    args = ap.parse_args()

    zip_path = RAW / "TNVED_1Mil_DclTovar200_22_12_2023.zip"
    download(DATA_URL, zip_path)

    df = load_declarations(zip_path)
    stats = {"raw_rows": len(df)}
    print(f"строк в файле: {len(df):,}")

    df = df.dropna()
    df["code"] = df["code"].str.replace(r"\D", "", regex=True)
    df = df[df["code"].str.len() == 10]
    df["group"] = df["code"].str[:2]
    df["norm"] = df["text"].map(normalize)
    df = df[df["norm"].str.len() >= 3]
    stats["valid_rows"] = len(df)

    # дубли: одинаковый нормализованный текст → одна строка с самой частой группой
    counts = df.groupby(["norm", "group"]).size().rename("cnt").reset_index()
    n_groups_per_text = counts.groupby("norm")["group"].nunique()
    stats["unique_texts"] = int(len(n_groups_per_text))
    stats["conflicting_texts"] = int((n_groups_per_text > 1).sum())
    best = counts.sort_values(["norm", "cnt"], ascending=[True, False]).drop_duplicates("norm")
    first_text = df.drop_duplicates("norm").set_index("norm")["text"]
    best["text"] = best["norm"].map(first_text)
    dedup = best[["text", "norm", "group"]].reset_index(drop=True)
    print(f"уникальных текстов: {len(dedup):,}, из них с разными группами: {stats['conflicting_texts']:,}")

    sample = dedup.sample(n=min(args.n, len(dedup)), random_state=SEED)
    vc = sample["group"].value_counts()
    rare = vc[vc < 2].index
    sample = sample[~sample["group"].isin(rare)]
    stats["sample_rows"] = len(sample)
    stats["dropped_rare_groups"] = list(rare)

    train, test = train_test_split(sample, test_size=0.2, random_state=SEED, stratify=sample["group"])
    stats["train_rows"], stats["test_rows"] = len(train), len(test)
    stats["n_groups"] = int(sample["group"].nunique())
    stats["group_counts"] = sample["group"].value_counts().sort_index().to_dict()

    PROCESSED.mkdir(parents=True, exist_ok=True)
    train.to_parquet(PROCESSED / "train.parquet", index=False)
    test.to_parquet(PROCESSED / "test.parquet", index=False)

    if args.tender_dir.exists():
        prices = load_prices(args.tender_dir)
        registry = load_registry(args.tender_dir)
        prices.to_parquet(PROCESSED / "prices.parquet", index=False)
        registry.to_parquet(PROCESSED / "registry.parquet", index=False)
        stats["prices_rows"], stats["registry_rows"] = len(prices), len(registry)
        print(f"прайсы: {len(prices)}, реестр: {len(registry)}")
    else:
        print(f"нет папки с разметкой {args.tender_dir} — внешние наборы пропущены")

    save_json(stats, RESULTS / "data_stats.json")
    print(f"train {len(train):,} / test {len(test):,}, групп {stats['n_groups']}")


if __name__ == "__main__":
    main()

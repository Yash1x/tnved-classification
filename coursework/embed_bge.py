"""Шаг 3а. Эмбеддинги bge-m3 через Ollama для модели M2.

bge-m3 превращает текст в вектор из 1024 чисел (тот же, что в RAG-лабе).
Считаем на подвыборке (как в ТЗ, ~50 тыс.): 40 тыс. из train, 10 тыс. из test,
плюс прайсы и реестр целиком. Результат кешируется в data/emb/*.npy.

Нужен запущенный Ollama с моделью bge-m3:  docker exec ollama ollama pull bge-m3
Запуск:  python coursework/embed_bge.py [--train-n 40000 --test-n 10000]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, PROCESSED, SEED, normalize  # noqa: E402

OLLAMA = "http://localhost:11434"
EMB = DATA / "emb"
BATCH = 64
MAX_CHARS = 1000  # длинные декларации обрезаем: суть товара почти всегда в начале


def embed(texts: list[str]) -> np.ndarray:
    out = []
    t0 = time.time()
    for i in range(0, len(texts), BATCH):
        batch = [t[:MAX_CHARS] for t in texts[i:i + BATCH]]
        r = requests.post(f"{OLLAMA}/api/embed", json={
            "model": "bge-m3", "input": batch, "truncate": True,
            "options": {"num_ctx": 8192, "num_batch": 8192}, "keep_alive": "30m"}, timeout=600)
        r.raise_for_status()
        out.extend(r.json()["embeddings"])
        done = i + len(batch)
        if done % (BATCH * 20) == 0 or done == len(texts):
            rate = done / (time.time() - t0)
            print(f"  {done}/{len(texts)}  {rate:.0f} текстов/с", flush=True)
    emb = np.asarray(out, dtype=np.float32)
    return emb / np.linalg.norm(emb, axis=1, keepdims=True)  # нормируем: скалярное произведение = косинус


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-n", type=int, default=40_000)
    ap.add_argument("--test-n", type=int, default=10_000)
    args = ap.parse_args()
    EMB.mkdir(parents=True, exist_ok=True)

    train = pd.read_parquet(PROCESSED / "train.parquet")
    test = pd.read_parquet(PROCESSED / "test.parquet")
    # стратифицированные подвыборки: доли групп как в исходных данных
    tr_s = train.groupby("group", group_keys=False).apply(
        lambda g: g.sample(frac=args.train_n / len(train), random_state=SEED)).reset_index(drop=True)
    te_s = test.groupby("group", group_keys=False).apply(
        lambda g: g.sample(frac=args.test_n / len(test), random_state=SEED)).reset_index(drop=True)
    # pandas 3: groupby().apply() не возвращает столбец группировки — восстанавливаем по тексту (он уникален)
    tr_s["group"] = tr_s["norm"].map(train.set_index("norm")["group"])
    te_s["group"] = te_s["norm"].map(test.set_index("norm")["group"])
    tr_s.to_parquet(PROCESSED / "train_sub.parquet", index=False)
    te_s.to_parquet(PROCESSED / "test_sub.parquet", index=False)

    sets = {
        "train_sub": tr_s["norm"].tolist(),
        "test_sub": te_s["norm"].tolist(),
        "prices": pd.read_parquet(PROCESSED / "prices.parquet")["text"].map(normalize).tolist(),
        "registry": pd.read_parquet(PROCESSED / "registry.parquet")["text"].map(normalize).tolist(),
    }
    for name, texts in sets.items():
        path = EMB / f"{name}.npy"
        if path.exists() and np.load(path, mmap_mode="r").shape[0] == len(texts):
            print(f"{name}: уже есть")
            continue
        print(f"{name}: {len(texts)} текстов", flush=True)
        np.save(path, embed(texts))


if __name__ == "__main__":
    main()

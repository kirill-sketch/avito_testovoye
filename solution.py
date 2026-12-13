"""Обучение, локальная проверка и формирование answer.csv."""

import argparse
import csv
import json
import os
from pathlib import Path

# Ограничиваем BLAS до импорта NumPy для воспроизводимости на CPU.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from prices import VERTICALS, clean, extract, features


def load(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class Dataset:
    """Строка матрицы соответствует кандидату, owner хранит индекс диалога."""

    def __init__(self, rows):
        self.rows = rows
        self.ids = [r["chat_id"] for r in rows]
        self.vertical = np.array([r["vertical"] for r in rows])
        self.gold = np.array([r.get("target", "NONE") for r in rows])
        self.owner, self.raw, self.local, self.around = [], [], [], []
        self.baseline = ["NONE"] * len(rows)
        matrix = []
        for j, r in enumerate(rows):
            messages = json.loads(r["payload"])
            texts = [clean(m["text"]) for m in messages]
            sides = [m["side"] for m in messages]
            spans = extract(messages, texts)
            if spans:
                self.baseline[j] = max(spans, key=lambda s: s.number).raw
            for pos, span in enumerate(spans):
                f, local, around = features(r["vertical"], texts, sides, spans, span, pos)
                self.owner.append(j)
                self.raw.append(span.raw)
                self.local.append(local)
                self.around.append(around)
                matrix.append(f)
        self.x = np.asarray(matrix, dtype=np.float32)
        self.owner = np.array(self.owner, dtype=int)
        self.raw = np.array(self.raw, dtype=str)
        # Цель — совпадение с итоговой строкой. Более низкое предложение
        # тоже может быть ценой, но не является ответом для всего диалога.
        self.y = (self.raw == self.gold[self.owner]).astype(int)

    def best(self, prob):
        # В диалоге остаётся один ответ. При равенстве оценок берём первый.
        conf = np.zeros(len(self.rows))
        best = ["NONE"] * len(self.rows)
        for j, price, p in zip(self.owner, self.raw, prob):
            if p > conf[j]:
                best[j], conf[j] = price, p
        return np.array(best), conf


def score(gold, pred):
    p = int(np.sum(pred != "NONE"))
    t = int(np.sum(gold != "NONE"))
    c = int(np.sum((gold != "NONE") & (gold == pred)))
    return 2 * c / max(1, p + t), p, t, c


def report(ds, pred, name):
    pred = np.asarray(pred)
    vals = [score(ds.gold[ds.vertical == v], pred[ds.vertical == v]) for v in VERTICALS]
    print(name, "macro-F1", round(float(np.mean([x[0] for x in vals])), 6), flush=True)
    for v, (f1, p, t, c) in zip(VERTICALS, vals):
        print(f"  {v:10} F1={f1:.5f} P={p} T={t} C={c}", flush=True)


def text_scores(train, other, folds):
    # Для каждого диалога обучаем линейную модель без его меток.
    outputs = []
    for field in ("local", "around"):
        tf = TfidfVectorizer(
            analyzer="char", ngram_range=(2, 5), min_df=4, sublinear_tf=True, dtype=np.float32
        )
        x = tf.fit_transform(getattr(train, field))
        z = tf.transform(getattr(other, field))
        p = np.zeros(x.shape[0])
        model = LogisticRegression(C=10, max_iter=200)
        for fit, hold in folds:
            model.fit(x[fit], train.y[fit])
            p[hold] = model.decision_function(x[hold])
        model.fit(x, train.y)
        outputs.append((p, model.decision_function(z)))
    return (
        np.column_stack([ds.x] + [pair[i] for pair in outputs])
        for i, ds in enumerate((train, other))
    )


def split(ds, k):
    groups = np.array(ds.ids)[ds.owner]
    return list(GroupKFold(n_splits=k, shuffle=True, random_state=42).split(ds.x, groups=groups))


def train_model(x, y, seed):
    model = CatBoostClassifier(
        iterations=430,
        depth=6,
        learning_rate=0.09,
        l2_leaf_reg=3,
        thread_count=2,
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
    )
    return model.fit(x, y)


def save(path, ds, pred):
    if len(set(ds.ids)) != len(ds.ids) or len(pred) != len(ds.ids):
        raise ValueError("Повтор chat_id или неверное число предсказаний")
    for row, answer in zip(ds.rows, pred):
        if not answer.strip() or (
            answer != "NONE"
            and not any(answer in m["text"] and not m["side"] for m in json.loads(row["payload"]))
        ):
            raise ValueError(f"Недопустимый ответ для {row['chat_id']}")
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(zip(ds.ids, pred))
    check = load(path)
    if check != [dict(chat_id=i, target_price=t) for i, t in zip(ds.ids, pred)]:
        raise ValueError("Данные изменились после записи CSV")
    print(f"{path} — {len(check)} строк", flush=True)


SEEDS = (42, 1337)
THRESHOLD = 0.4


def predict(train, other, evaluate=False):
    x, z = text_scores(train, other, split(train, 5))
    probabilities = []
    for seed in SEEDS:
        print(f"CatBoost, seed={seed}", flush=True)
        model = train_model(x, train.y, seed)
        probabilities.append(model.predict_proba(z, thread_count=2)[:, 1])
        if evaluate and len(probabilities) == 1:
            first, prob = other.best(probabilities[0])
            report(other, np.where(prob >= THRESHOLD, first, "NONE"), "Один CatBoost")
    best, conf = other.best(np.mean(probabilities, axis=0))
    if evaluate:
        for threshold in (0.35, 0.4, 0.45, 0.5):
            report(other, np.where(conf >= threshold, best, "NONE"), f"Порог {threshold}")
    return np.where(conf >= THRESHOLD, best, "NONE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--validate", action="store_true", help="Оценка на val без чтения test")
    args = parser.parse_args()
    train = load(args.data / "train.csv")
    val = load(args.data / "val.csv")
    if args.validate:
        ds = Dataset(val)
        report(ds, ds.baseline, "Максимальное числовое значение")
        covered = len(set(ds.owner[ds.y == 1]))
        print(f"Точный фрагмент найден для {covered} из {sum(ds.gold != 'NONE')} цен", flush=True)
        pred = predict(Dataset(train), ds, evaluate=True)
        report(ds, pred, "Итог на val")
    else:
        ds = Dataset(load(args.data / "test.csv"))
        print("Обучение на train + val", flush=True)
        pred = predict(Dataset(train + val), ds)
        save(args.output, ds, pred)


if __name__ == "__main__":
    main()

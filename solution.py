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

import joblib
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
        self.spans = []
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
            self.spans.append(spans)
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


def split(ds, k):
    groups = np.array(ds.ids)[ds.owner]
    return list(GroupKFold(n_splits=k, shuffle=True, random_state=42).split(ds.x, groups=groups))


def train_model(x, y, seed):
    model = CatBoostClassifier(
        iterations=430,
        depth=6,
        learning_rate=0.09,
        l2_leaf_reg=3,
        thread_count=1,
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


SEED = 42
THRESHOLD = 0.4


def augment(ds, columns):
    # Убираем малые численные различия до выбора границ разбиений деревьев.
    return np.column_stack([ds.x, *[np.round(col, 2) for col in columns]]).astype(np.float32)


def fit_text(train):
    """Внутренние разбиения формируют признаки для CatBoost без меток своего чата."""
    folds = split(train, 5)
    models, columns = {}, []
    for field in ("local", "around"):
        tf = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=4, sublinear_tf=True)
        x = tf.fit_transform(getattr(train, field))
        out = np.empty(x.shape[0])
        model = LogisticRegression(C=10, max_iter=200)
        for fit, hold in folds:
            model.fit(x[fit], train.y[fit])
            out[hold] = model.decision_function(x[hold])
        model.fit(x, train.y)
        models[field] = (tf, model)
        columns.append(out)
    return models, augment(train, columns)


def transform(models, ds):
    columns = []
    for field, (tf, model) in models.items():
        columns.append(model.decision_function(tf.transform(getattr(ds, field))))
    return augment(ds, columns)


def fit(train):
    models, x = fit_text(train)
    return models, train_model(x, train.y, SEED)


def probabilities(bundle, ds):
    if not len(ds.owner):
        return np.empty(0)
    models, tree = bundle
    return tree.predict_proba(transform(models, ds), thread_count=1)[:, 1]


def infer(bundle, ds, threshold=THRESHOLD):
    from decision import decide

    return decide(ds, probabilities(bundle, ds), threshold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate", action="store_true", help="Обучение на train, оценка на val")
    mode.add_argument("--save-model", type=Path, help="Сохранить локальную модель после обучения")
    mode.add_argument("--predict", type=Path, help="Загрузить свою модель и обработать только test")
    args = parser.parse_args()
    if args.validate:
        ds = Dataset(load(args.data / "val.csv"))
        report(ds, ds.baseline, "Максимум всех сумм")
        trained = fit(Dataset(load(args.data / "train.csv")))
        report(ds, infer(trained, ds), "Одна модель и правила выбора")
        return
    if args.predict:
        bundle = joblib.load(args.predict)
    else:
        print("Обучение на train + val", flush=True)
        bundle = fit(Dataset(load(args.data / "train.csv") + load(args.data / "val.csv")))
        if args.save_model:
            args.save_model.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(bundle, args.save_model)
    ds = Dataset(load(args.data / "test.csv"))
    pred = infer(bundle, ds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, ds, pred)


if __name__ == "__main__":
    main()

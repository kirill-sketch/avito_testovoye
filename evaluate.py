"""Воспроизводимое сравнение моделей. Кэш содержит данные и остаётся локально."""

import argparse
from pathlib import Path
from solution import (
    Dataset,
    VERTICALS,
    SEED,
    THRESHOLD,
    load,
    fit_text,
    transform,
    train_model,
    score,
    report,
)
import joblib
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def experiment(rows, holdout, dest):
    train = Dataset(rows)
    check = Dataset(holdout)
    models, x = fit_text(train)
    z = transform(models, check)
    probs = []
    for seed in (SEED, 1337):
        model = train_model(x, train.y, seed)
        probs.append(model.predict_proba(z, thread_count=1)[:, 1])
    joblib.dump((check, np.array(probs)), dest)


def compute(data, cache, cv):
    rows = load(data / "train.csv")
    if cv:
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
        labels = [r["vertical"] + str(r["target"] != "NONE") for r in rows]
        groups = [r["chat_id"] for r in rows]
        for i, (fit, hold) in enumerate(splitter.split(rows, labels, groups)):
            print("Разбиение", i + 1, flush=True)
            experiment([rows[j] for j in fit], [rows[j] for j in hold], cache / f"fold{i}.joblib")
    else:
        experiment(rows, load(data / "val.csv"), cache / "val.joblib")


def paired_interval(gold, vertical, single, ensemble):
    """Парный стратифицированный bootstrap по чатам с фиксированными прогнозами."""
    rng = np.random.default_rng(SEED)
    diff = np.zeros(20000)
    for name in VERTICALS:
        mask = vertical == name
        g, a, b = gold[mask], single[mask], ensemble[mask]
        pos = g != "NONE"
        # Группировка по одинаковым вкладам в T, P, C эквивалентна выборке строк.
        stats = np.column_stack([pos, a != "NONE", pos & (a == g), b != "NONE", pos & (b == g)])
        groups, counts = np.unique(stats, axis=0, return_counts=True)
        t, p1, c1, p2, c2 = (rng.multinomial(len(g), counts / len(g), size=len(diff)) @ groups).T
        diff += (2 * c2 / np.maximum(t + p2, 1) - 2 * c1 / np.maximum(t + p1, 1)) / len(VERTICALS)
    return np.quantile(diff, [0.025, 0.975]) * 100


def summarize(sets):
    from decision import decide
    from types import SimpleNamespace

    def concat(attr):
        return np.concatenate([getattr(d, attr) for d, _ in sets])

    ds = SimpleNamespace(gold=concat("gold"), vertical=concat("vertical"))

    def predictions(threshold, ensemble=False):
        return np.concatenate(
            [decide(d, p.mean(axis=0) if ensemble else p[0], threshold) for d, p in sets]
        )

    best = [d.best(p[0]) for d, p in sets]
    naive = np.concatenate([np.where(conf >= THRESHOLD, b, "NONE") for b, conf in best])
    covered = np.concatenate([d.best(d.y)[0] != "NONE" for d, _ in sets])
    report(ds, concat("baseline"), "Максимум всех кандидатов")
    report(ds, naive, "Один CatBoost без правил выбора")
    for threshold in (0.3, 0.35, 0.4, 0.45, 0.5):
        report(ds, predictions(threshold), f"Порог {threshold}")
    single = predictions(THRESHOLD)
    ensemble = predictions(THRESHOLD, True)
    report(ds, single, "Итог, один CatBoost")
    report(ds, ensemble, "Два CatBoost")
    print(
        "Разность F1 в п.п., 95% интервал", paired_interval(ds.gold, ds.vertical, single, ensemble)
    )
    print("Чаты с разными ответами", int(sum(single != ensemble)))
    for v in VERTICALS:
        pos = (ds.vertical == v) & (ds.gold != "NONE")
        print(
            v,
            "найдено кандидатов с точным текстом",
            sum(covered & pos),
            "из",
            sum(pos),
            "пропущено",
            sum(pos & (single == "NONE")),
            "другая сумма",
            sum(pos & (single != "NONE") & (single != ds.gold)),
        )
    if len(sets) > 1:
        for i, (d, p) in enumerate(sets):
            for name, col in [("Один", p[0]), ("Два", p.mean(axis=0))]:
                pred = decide(d, col, THRESHOLD)
                macro = np.mean(
                    [score(d.gold[d.vertical == v], pred[d.vertical == v])[0] for v in VERTICALS]
                )
                print("Разбиение", i + 1, name, round(float(macro), 6))


def main():
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cv", action="store_true", help="Три внешних разбиения только на train")
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        cache = Path(temp)
        compute(args.data, cache, args.cv)
        summarize([joblib.load(p) for p in sorted(cache.glob("*.joblib"))])


if __name__ == "__main__":
    main()

"""Сквозная проверка от JSON реплик до CSV с локально обученной моделью."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from solution import Dataset, infer, joblib, load, save

# Строка покупателя, реплика продавца помечена символом >.
CASES = [
    ("Goods", ["За 12 тысяч заберу.", ">Могу за 14.", "Ну максимум 13 тысяч."], "13 тысяч"),
    ("Goods", ["Готов купить за 15 000 ₽", ">Нет", "Дам 12 тысяч"], "15 000 ₽"),
    ("Transport", ["Предлагаю 140к", "Мой бюджет сто пятьдесят тысяч"], "сто пятьдесят тысяч"),
    ("Realty", ["Бюджет от 4,2 до 4,5 млн"], "4,5 млн"),
    ("Services", ["Бюджет 12–15 тысяч рублей"], "15 тысяч рублей"),
    ("Goods", ["Торг возможен?", ">За 14 тысяч отдам", "Дорого"], "NONE"),
    ("Goods", ["Скидку 1 500 рублей сделаете?"], "NONE"),
    ("Goods", ["Доставка стоит 500 рублей?"], "NONE"),
    ("Transport", ["Обмен? Доплачу 50 тысяч"], "NONE"),
    ("Services", ["За 12,5к заберу, доставка 600 ₽"], "12,5к"),
    ("Goods", ["За 4000 не готов купить.", "Предлагаю 3000"], "3000"),
    ("Goods", ["За 12 500 заберу", ">Не подходит."], "12 500"),
    ("Goods", ["Привет!", ">Цена в объявлении", "Спасибо"], "NONE"),
]


def rows():
    return [
        dict(
            chat_id=f"{i:03d}",
            vertical=v,
            payload=json.dumps(
                [dict(side=t.startswith(">"), text=t.removeprefix(">")) for t in texts],
                ensure_ascii=False,
            ),
        )
        for i, (v, texts, _) in enumerate(CASES)
    ]


def check(bundle):
    ds = Dataset(rows())
    predictions = infer(bundle, ds)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "answer.csv"
        save(path, ds, predictions)
        answers = load(path)
    errors = []
    for row, (_, _, target) in zip(answers, CASES, strict=True):
        if row["target_price"] != target:
            errors.append((row["chat_id"], target, row["target_price"]))
    if errors:
        raise AssertionError(errors)
    print(f"Пройдено сценариев — {len(CASES)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    check(joblib.load(parser.parse_args().model))

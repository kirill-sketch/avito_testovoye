"""Проверки на искусственных диалогах. Исходные данные не нужны."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from prices import clean, extract, value
from decision import decide
from examples import rows, CASES
from solution import Dataset, load, save, score


class Checks(unittest.TestCase):
    def test_scoring_example(self):
        gold = np.array(["13 тысяч", "NONE", "8.5к", "шесть сотен", "NONE"])
        pred = np.array(["13 тысяч", "1 лям", "8к", "NONE", "NONE"])
        self.assertEqual(score(gold, pred), (1 / 3, 3, 3, 1))

    def test_original_spans(self):
        messages = [
            {"side": True, "text": "Отдам за 15 тысяч"},
            {"side": False, "text": r"<PHONE-#0> \uD83C\uDF1E за 12,5К?"},
            {"side": False, "text": "До 13–14 тысяч или 14\u00a0000 ₽"},
            {"side": False, "text": "За шесть сотен заберу"},
        ]
        spans = extract(messages, [clean(m["text"]) for m in messages])
        self.assertEqual(
            [s.raw for s in spans], ["12,5К", "13", "14 тысяч", "14\u00a0000 ₽", "шесть сотен"]
        )
        for s in spans:
            self.assertEqual(messages[s.turn]["text"][s.start : s.end], s.raw)

    def test_amounts(self):
        for raw, expected in [
            ("сто пятьдесят тысяч", 150000),
            ("шесть сотен", 600),
            ("Две тысячи пятьсот рублей", 2500),
            ("полтора миллиона", 1500000),
            ("1 млн 200 тыс", 1200000),
            ("12,5к", 12500),
            ("15 000 ₽", 15000),
            ("1,25 млн", 1250000),
            ("1.500.000", 1500000),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(value(raw), expected)

    def test_decisions(self):
        ds = Dataset(rows())
        # При очень низкой и очень высокой оценке проверяем независимые от
        # модели правила для явно сформулированных предложений и расходов.
        for confidence in [0.01, 0.99]:
            results = decide(ds, np.full(len(ds.owner), confidence))
            for (_, messages, expected), pred in zip(CASES, results, strict=True):
                with self.subTest(messages=messages, confidence=confidence):
                    self.assertEqual(pred, expected)

    def test_implicit_offers(self):
        ds = Dataset(
            [
                dict(
                    chat_id="01",
                    vertical="Transport",
                    payload=json.dumps(
                        [{"side": False, "text": "120?"}, {"side": False, "text": "130?"}]
                    ),
                )
            ]
        )
        self.assertEqual(decide(ds, [0.92, 0.56])[0], "130")
        self.assertEqual(decide(ds, [0.92, 0.13])[0], "120")
        self.assertEqual(decide(ds, [0.12, 0.13])[0], "NONE")

    def test_range_and_rejection(self):
        for text, expected in [
            ("Предлагаю 500, но мой бюджет 100000", "100000"),
            ("Бюджет 900 тыс – 1 млн", "1 млн"),
            ("Готов купить за 5 000 рублей, доплата при обмене 7000", "5 000 рублей"),
            ("Скидку 500 сделаете?", "NONE"),
            ("Доплату предлагаю 2 000", "NONE"),
            ("Сколько будет стоить доставка за 500?", "NONE"),
            ("Максимум 12,5к?", "12,5к"),
        ]:
            with self.subTest(text=text):
                ds = Dataset(
                    [
                        dict(
                            chat_id="01",
                            vertical="Goods",
                            payload=json.dumps([{"side": False, "text": text}]),
                        )
                    ]
                )
                self.assertEqual(decide(ds, np.full(len(ds.owner), 0.99))[0], expected)

    def test_csv(self):
        rows = [
            dict(chat_id=i, vertical="Goods", payload=json.dumps([dict(side=False, text=t)]))
            for i, t in [("007", "За 12,5к?"), ("008", "Возможен торг?")]
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "answer.csv"
            save(path, Dataset(rows), ["12,5к", "NONE"])
            self.assertEqual(
                load(path),
                [
                    {"chat_id": "007", "target_price": "12,5к"},
                    {"chat_id": "008", "target_price": "NONE"},
                ],
            )


if __name__ == "__main__":
    unittest.main()

"""Проверки на искусственных диалогах. Исходные данные не нужны."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from prices import clean, extract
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

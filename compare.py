"""Сверка двух файлов Stepik по строковым chat_id без печати переписок."""

import argparse
import csv
import hashlib
from pathlib import Path


def answers(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        rows = csv.DictReader(src)
        if rows.fieldnames != ["chat_id", "target_price"]:
            raise ValueError(f"{path} — неверный заголовок")
        result = {}
        for row in rows:
            key, value = row["chat_id"], row["target_price"]
            if not key or key in result or not value or None in row:
                raise ValueError(f"{path} — ошибка в строке {rows.line_num}")
            result[key] = value
    return result


def compare(first, second):
    a, b = answers(first), answers(second)
    if a.keys() != b.keys():
        raise ValueError("Разные множества chat_id")
    changed = [key for key in a if a[key] != b[key]]
    flips = sum("NONE" in (a[key], b[key]) for key in changed)
    return len(a), len(changed), flips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    for path in (args.first, args.second):
        print(path, hashlib.sha256(path.read_bytes()).hexdigest())
    total, different, switches = compare(args.first, args.second)
    print(
        f"Совпало {total - different} из {total}. Цена ↔ NONE — {switches}. Изменилась сумма — {different - switches}."
    )
    raise SystemExit(int(different > 0))

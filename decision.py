"""Финальный выбор из реплик покупателя. Число и строка ответа хранятся отдельно."""

import json
import re
from dataclasses import dataclass

import numpy as np

from prices import norm


@dataclass(frozen=True)
class Offer:
    raw: str
    amount: float
    confidence: float
    explicit: bool
    currency: str


# Отсекаем только явно выраженные расходы или отказ вблизи самой суммы.
COST_LEFT = re.compile(
    r"(?:\bскидк\w*|\bскидоч\w*|\bскин(?:уть|ете|ешь|ьте|ьте-ка)|\bсброс\w*|\bдопла[тч]\w*(?: при обмене)?|\bдоставк[ауи]|"
    r"\bпересылк\w*|\bкомисси\w*|\bсверху|\bза доставку)"
    r"(?:\s+(?:на|в|за|еще|будет|стоит|рублей|составит|предлагаю|предложу|в размере|примерно|всего)){0,3}[\s:—=-]*$"
)
COST_RIGHT = re.compile(
    r"^(?:%|(?:на |за )?(?:доставк[ауи]|пересылк[ауи]|скидк[аиу]|допла[тч]\w*|сверху|скинете|сбросите)\b)"
)
REFUSAL = re.compile(
    r"^(?:я )?(?:не (?:готов(?:а)?|возьму|потяну|куплю|буду брать|заберу|устраивает)|"
    r"(?:слишком )?дорого|мне дорого|дороговато|много для меня|очень дорого|(?:уже )?наш(?:ел|ла|ли))\b"
)
DIRECT_LEFT = re.compile(
    r"\b(?:бюджет(?:ом)?|потолок|максимум|могу (?:дать|предложить|заплатить)|"
    r"дам|предлагаю|предложу|готов(?:а)? (?:купить|взять|забрать|заплатить)|"
    r"заберу|куплю|возьму|моя цена|по рукам|у меня максимум|рассчитываю|рассчитывал[аи]?|"
    r"готов(?:а)? за|готов(?:а)? отдать|сниму|цену вижу|мой предел|готов потратить|рассчитываем|планирую уложиться)"
    r"(?:\s+(?:на|в|за|до|от|около|примерно|только|не более|где-то|всего|максимум|не больше)){0,3}[\s,:=—-]*$"
)
DIRECT_RIGHT = re.compile(
    r"^(?:заберу|куплю|возьму|беру|дам|предлагаю|предложу|(?:я )?соглас(?:ен|на)|готов(?:а)? (?:купить|взять|забрать)|"
    r"и (?:заберу|по рукам)|отдадите|продадите|готовы взять|возьмете|потолок|мой бюджет)\b"
)
NON_PRICE = re.compile(
    r"^(?:пач\w*|пластин\w*|пар[ыау]|комплект\w*|км|мм|см|м²|кг|минут\w*|чел\w*|шт\w*|лет|дней|год\w*|этаж\w*|метр\w*|час\w*)\b"
)
CONNECTOR = re.compile(r"(?:[-—–]|до)")


def currency(raw):
    if re.search(r"\$|доллар", raw, re.I):
        return "USD"
    if "€" in raw:
        return "EUR"
    if "дирхам" in raw.lower():
        return "AED"
    return "RUB"


def intent(left, right):
    left = norm(left)
    suffix = norm(right)
    right = suffix.lstrip(" ,:;–—-")
    # «С доставкой 5 000» может быть полной ценой, «за доставку 500» — расход.
    if COST_LEFT.search(left) or COST_RIGHT.search(suffix) or NON_PRICE.search(suffix):
        return "exclude"
    if (
        REFUSAL.search(right)
        and not re.search(r"\b(?:выше|больше|свыше|меньше)$", left)
        or re.search(
            r"\bне (?:заплачу|дам|отдам|возьму|куплю|заберу|готов(?:а)?(?: купить)?) (?:даже )?за$",
            left,
        )
    ):
        return "exclude"
    if re.search(
        r"\b(?:не|уже|раньше|мне)\s+(?:предлагают|предлагали|купил|взял|нашел|заберу|куплю|дам|готов за|возьму)(?: за)?$",
        left,
    ):
        return "model"
    if re.search(r"\b(?:час|день|месяц|год|метр|минут|пробег|размер|площадь|возраст)\s*$", left):
        return "model"
    if re.match(r"^(?:максимум|по рукам|уступите|договоримся)\b", right) and re.search(
        r"\bза$", left
    ):
        return "explicit"
    if DIRECT_LEFT.search(left) or DIRECT_RIGHT.search(right):
        return "explicit"
    return "model"


def offers(messages, spans, scores):
    """Связываем границы диапазона только в одной реплике, с общим контекстом."""
    i = 0
    while i < len(spans):
        first = last = spans[i]
        text = messages[first.turn]["text"]
        start = i
        if i + 1 < len(spans) and spans[i + 1].turn == first.turn:
            nxt = spans[i + 1]
            if CONNECTOR.fullmatch(norm(text[first.end : nxt.start])):
                last = nxt
                i += 1
        a = spans[start - 1].end if start and spans[start - 1].turn == first.turn else 0
        b = (
            spans[i + 1].start
            if i + 1 < len(spans) and spans[i + 1].turn == first.turn
            else len(text)
        )
        left, right = text[a : first.start], text[last.end : b]
        role = intent(left, right)
        if role != "exclude":
            # «12–15 тысяч» — общая единица относится к обеим границам.
            # При двух разных обозначениях, например «1 млн – 900 тыс», сравниваем числа.
            chosen = last
            if first != last and first.number > last.number:
                chosen = first
            confidence = max(scores[start : i + 1])
            yield Offer(
                chosen.raw, chosen.number, confidence, role == "explicit", currency(chosen.raw)
            )
        i += 1


def choose(messages, spans, scores, threshold=0.4):
    candidates = [
        o for o in offers(messages, spans, scores) if o.explicit or o.confidence >= threshold
    ]
    if not candidates:
        return "NONE"
    # Не сравниваем разные валюты по номиналу. Среди равных сумм модель
    # определяет предпочтительное написание, текст никогда не генерируется.
    if len({c.currency for c in candidates}) > 1:
        return max(candidates, key=lambda c: (c.explicit, c.confidence)).raw
    # При торге «350 тысяч» и «380» могут означать суммы одного порядка.
    # Не приписываем тысячный множитель числу без контекста.
    biggest = max(c.amount for c in candidates)
    if not all(c.explicit for c in candidates) and any(
        0 < c.amount <= biggest / 100 and re.fullmatch(r"\d+(?:[.,]\d+)?", c.raw)
        for c in candidates
    ):
        return max(candidates, key=lambda c: (c.explicit, c.confidence)).raw
    return max(candidates, key=lambda c: (c.amount, c.confidence)).raw


def decide(ds, scores, threshold=0.4):
    result = []
    cursor = 0
    for row, spans in zip(ds.rows, ds.spans):
        count = len(spans)
        result.append(
            choose(json.loads(row["payload"]), spans, scores[cursor : cursor + count], threshold)
            if count
            else "NONE"
        )
        cursor += count
    if cursor != len(scores):
        raise ValueError("Число оценок не совпадает с числом кандидатов")
    return np.asarray(result)

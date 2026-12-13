"""Кандидаты из исходных сообщений и признаки для выбора итоговой цены."""

import re
from dataclasses import dataclass

VERTICALS = ("Goods", "Transport", "Realty", "Services")
# Закрываем служебные метки пробелами той же длины, сохраняя координаты.
HIDDEN = re.compile(r"<[^<>\n]{1,70}>|\\u[0-9a-fA-F]{4}")
NUMBER = r"(?:\d{1,5}(?:[ \u00a0\u202f]\d{3}(?!\d)){1,3}|\d+(?:(?:[.,:’']\d+|\.[ ]\d{3})){1,2}|\d+)"
MILLION = r"(?:млн|миллион(?:а|ов)?|милион|мильон|мил|мл|лям(?:а|ов)?|лимон(?:а|ов)?|кк|м)"
THOUSAND = r"(?:тысяч[аиуе]?|тыщ[аиу]?|тысч?|тыр|тис|тыч|т|к|k)"
RUB = r"(?:рублей|рубля|рубль|руб|р|рэ|₽|\$|€|доллар(?:ов|а)?|дирхам)"
_SMALL = dict(
    enumerate(
        "ноль один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать".split()
    )
)
AMOUNTS = {name: n for n, name in _SMALL.items()}
AMOUNTS.update(
    {
        w: i * 10
        for i, w in enumerate(
            "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split(),
            2,
        )
    }
)
AMOUNTS.update(
    {
        w: i * 100
        for i, w in enumerate(
            "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот".split(), 1
        )
    }
)
AMOUNTS.update(
    {
        "одна": 1,
        "одну": 1,
        "две": 2,
        "полтора": 1.5,
        "полторы": 1.5,
        "полмиллиона": 500000,
        "трехсот": 300,
        "сотку": 100,
        "полтинник": 50,
        "единичку": 1,
        "десятку": 10,
        "пятерку": 5,
    }
)
SCALES = {
    "сотен": 100,
    "сотни": 100,
    "тысяча": 1000,
    "тысячу": 1000,
    "тысячи": 1000,
    "тысяч": 1000,
    "тыщу": 1000,
    "тыщ": 1000,
    "миллион": 1000000,
    "миллиона": 1000000,
    "миллионов": 1000000,
    "лям": 1000000,
    "лимон": 1000000,
    "милион": 1000000,
    "мильон": 1000000,
}
WORD = (
    "(?:" + "|".join(sorted([*AMOUNTS, *SCALES], key=len, reverse=True)).replace("е", "[её]") + ")"
)

SPACE = r"[ \u00a0\u202f]*"
SUFFIX = rf"(?:{SPACE}(?:{MILLION}(?:{SPACE}\d{{2,3}}(?:{SPACE}{THOUSAND})?)?|{THOUSAND})(?![а-яёa-z]{{2,}}))?"
CURRENCY = rf"(?:{SPACE}(?:\.{SPACE})?{RUB}(?![а-яёa-z]))?"
PRICE = re.compile(
    rf"(?:(?>{NUMBER})|(?<!\w)(?:миллион|лям|тысяч(?: за)?) +\d{{1,3}}|(?<!\w){WORD}(?!\w)(?: +{WORD}(?!\w)){{0,10}}){SUFFIX}{CURRENCY}"
    rf"(?![а-яёa-z0-9])|{NUMBER}",
    re.I,
)
AMOUNT = re.compile(NUMBER)


def clean(s):
    return HIDDEN.sub(lambda m: " " * len(m[0]), s)


def norm(s):
    return " ".join(s.lower().replace("ё", "е").split())


def value(raw):
    """Числовая оценка для сравнения. Возвращаемый текст всегда берётся из Span.raw."""
    raw = norm(raw).split("/")[0]
    m = AMOUNT.match(raw)
    if not m:
        # «тысяч за 15», «миллион 200», «сто пятьдесят тысяч».
        total = group = 0
        for word in re.findall(r"[а-я]+|\d+", raw):
            if word.isdigit():
                n = int(word) if len(word) < 16 else 0
                if total >= 1e6 and n < 1000:
                    return total + n * 1000
                if total == 1000 and raw.startswith("тысяч "):
                    return n * 1000
                group += n
            elif word in AMOUNTS:
                group += AMOUNTS[word]
            elif word in SCALES:
                total += (group or 1) * SCALES[word]
                group = 0
            elif re.fullmatch(THOUSAND, word):
                total += (group or 1) * 1000
                group = 0
            elif re.fullmatch(MILLION, word):
                total += (group or 1) * 1e6
                group = 0
        return total + group
    base = re.sub(r"[\s’']", "", m[0]).replace(",", ".").replace(":", ".")
    if len(base) > 18:
        return 0
    unit = raw[m.end() :].strip()
    if base.count(".") > 1 or (
        "." in base and len(base.split(".")[-1]) == 3 and not re.match(MILLION, unit)
    ):
        base = base.replace(".", "")
    x = float(base)
    if re.match(MILLION, unit):
        tail = re.search(r"\d{2,3}", unit)
        return x * 1e6 + (int(tail[0]) * 1000 if tail else 0)
    return x * (1000 if re.match(THOUSAND, unit) else 1)


@dataclass(frozen=True)
class Span:
    turn: int
    start: int
    end: int
    raw: str
    number: float


def extract(messages, texts):
    out = []
    for i, (msg, text) in enumerate(zip(messages, texts)):
        if msg["side"]:
            continue
        for match in PRICE.finditer(text):
            a, b = match.span()
            # Уберём двоеточие между часами и минутами из денежных выражений.
            if ":" in match[0] and not re.search(r":\d{3}", match[0]):
                continue
            if re.search(r"т\.\s*р$", match[0], re.I) and text[b : b + 1] == ".":
                b += 1
            rate = re.match(r"/ *(?:мес(?:яц)?|час|м2)\b", text[b:], re.I)
            if rate:
                b += rate.end()
            raw = msg["text"][a:b]
            if raw != text[a:b]:
                continue
            out.append(Span(i, a, b, raw, value(raw)))
    return out


# Фразы слева и справа от суммы имеют разный смысл. Отдельно учитываем
# вопросы продавца до суммы и реакцию на предложение после неё.
PATTERNS = [
    r"\bза\b",
    r"\bдо\b",
    r"\bпо\b",
    r"\bна\b",
    r"\bот\b",
    r"\bв\b",
    r"бюдж|бюжд|бюдже|бюдш|бюдь",
    r"рассчит|расчит|рассчет|расчет|планир|ориентир|надеял",
    r"макс|предел|потолок|больше|выше|крайн|последн|миним|лимит",
    r"заб[еи]р|забрат|купл|купит|покуп|возьм|беру|взять|выкуп|брать",
    r"отда|отд[ое]|прода|уступ|отпуст|отпущ|отпра|отпуст|отдад",
    r"готов|дава|согла|устро|договор|по рукам|сойдет|сторгу|сдела",
    r"предл[оа]|да[юмт]|дал бы|дам\b|дадите|даете|дайте|дашь",
    r"налич|нал\b|сегодня|сразу|сейчас|завтра|прие[хд]|надума|передума",
    r"мож|смож|возмож|получит|реаль|пойдет|рассмо|расмат|интересн|актуаль",
    r"цен|стоим|стои[тл]|ценник|дорог|дешев|стоит|почем",
    r"торг|скид|скин|сброс|скидк|сниз|подвин|скиды|уступ",
    r"доплат|обмен|меняю|менять|бартер|достав|пересыл|комисс|авито",
    r"сколько|како|какая|какие|скока|у вас|в объяв|указа|написа|почему",
    r"плат|хоч|хотел|могу|могли|думал|имею|есть|ден[ье]|сумм|выйдет|обойд",
    r"нет|не\b|дорог|мало|низк|смешн|спасиб|извин|увы|отказ|удач|неинтер",
    r"пробег|вложен|год|ремонт|размер|длин|ширин|высот|диаметр|этаж|км|метр",
    r"числ|день|час|врем|минут|лет|дней|срок|месяц|суток|человек|гост|ноч",
    r"\b(янв|фев|мар|апр|мая|май|июн|июл|авг|сен|окт|ноя|дек)",
    r"руб|тыс|миллион|млн|₽|\bтр\b",
    r"\?",
    r"\d",
    r"\+|%|х\d",
]
RX = [re.compile(x) for x in PATTERNS]
GREETING = re.compile(
    r"^(?:(?:здрав\w*|добры\w*|день|вечер|утро|привет\w*|салам|доброе|доброго|времени|суток|подскажите|пожалуйста)\b[\s.,!?]*)+"
)


def context(s):
    return re.sub(r"\d+(?:[.,]\d+)*", "0", s)


def features(vertical, texts, sides, spans, span, pos):
    i, a, b, raw, x = span.turn, span.start, span.end, span.raw, span.number
    left, right = norm(texts[i][:a]), norm(texts[i][b:])
    before = norm(" ".join(texts[max(0, i - 2) : i]))[-200:]
    after = norm(" ".join(texts[i + 1 : i + 3]))[:200]
    previous = norm(texts[i - 1])[-180:] if i else ""
    following = norm(texts[i + 1])[:180] if i + 1 < len(texts) else ""
    pre = GREETING.sub("", left)
    word = norm(raw)
    digits = re.sub(r"\D", "", word)
    suffix = re.sub(r"[\d\s.,:]", "", word)
    same = [s for s in spans if s.turn == i]
    numeric = [s for s in spans if s.number]
    prior = [s.number for s in spans[:pos] if s.number]
    later = [s.number for s in spans[pos + 1 :] if s.number]
    f = [
        *(vertical == v for v in VERTICALS),
        len(texts),
        i,
        len(texts) - i - 1,
        i / len(texts),
        sum(sides[:i]),
        sum(sides[i + 1 :]),
        i > 0 and sides[i - 1],
        i + 1 < len(sides) and sides[i + 1],
        len(left),
        len(right),
        len(left) + len(right),
        len(pre),
        len(previous),
        len(following),
        len(spans),
        len(numeric),
        len(same),
        pos,
        len(spans) - pos - 1,
        len(prior),
        len(later),
        same[0] == span,
        same[-1] == span,
        sum(s.raw == raw for s in spans),
        word in previous,
        word in following,
        any(word in norm(t) for t, side in zip(texts[:i], sides[:i]) if side),
        x,
        len(digits),
        len(raw),
        len(suffix),
        digits.endswith("0"),
        digits.endswith("00"),
        digits.endswith("000"),
        1900 <= x <= 2035,
        x > 0 and x % 5 == 0,
        "." in raw,
        "," in raw,
        " " in word,
        "₽" in raw,
        "р" in word,
        bool(re.match(MILLION, suffix)),
        bool(re.match(THOUSAND, suffix)),
        x >= max(prior, default=0),
        x >= max(later, default=0),
        x / max(prior + [1]),
        x / max(later + [1]),
        left.endswith(("-", "–", "—", "до")),
        right.startswith(("-", "–", "—")),
        right.startswith("?"),
        right.startswith((",", ".", "!", ")")),
        left.endswith((":", "=")),
        left.endswith("+"),
        right.startswith(("+", "%")),
        left.endswith("за"),
        bool(
            re.match(
                r"^(?:шт|км|мм|см|м2|мин|час|чел|год|лет|г\.|кг|дн|руб|сот|метр|дюйм|гб)", right
            )
        ),
        bool(re.match(r"^[а-яa-z]", texts[i][b:].lower())),
        bool(re.search(r"[а-яa-z]$", texts[i][:a].lower())),
    ]
    # Смысл предложения часто задают глагол и отрицание на расстоянии пары слов.
    near = pre[-38:] + " @ " + right[:38]
    f.extend(
        bool(re.search(pattern, near))
        for pattern in (
            r"\bза\s*@\s*(отда|отпра|заб|готов|воз[ьм]|прода|купи|купл|выкуп|беру|сдел|договор|рассм|мож|смож|возмож)",
            r"(готов|предл[оа]|заб[еи]|купл|даю|могу дать|давайте|отда|возьм|бюдж|рассчит|хотел|потолок|цен[ау]|край|максим).{0,14}@",
            r"@\s*(предл|дам|даю|отда|заб[еи]|возьм|готов|дава|край|потолок|по рукам|максим|устро|могу|реаль|интерес|рассмо)",
            r"@\s*(не готов|не буду|не могу|дорог|много|не потяну|наш[её]л|не интерес|не возьму)",
            r"(скид|скин|сброс|доплат|достав|комис|сверх|плюс).{0,14}@|@.{0,12}(сверху|доплат|скин|скид|достав)",
            r"(пробег|площад|размер|длина|высот|год|метр).{0,10}@",
            r"(бюдж|имею|улож|предел|потолок|ориентир|рассчит|расчит|на руках|по сумме|максим)",
            r"(сним|сдат|сдад|сда[её]|аренд|длительн|засел|прожив|счетчик|ку\b|коммун)",
            r"(рассроч|ипотек|первонач|взнос|одобри|ежемесяч|кредит)",
            r"(предлагают|предлагали|другие|наш[её]л|покупал|брал|объявлен|у вас|пишете|указа)",
            r"(продам|выкуп|возьмете|дади[тм]|оцен|скуп|заберете|отдать|отдам|сдать)",
        )
    )
    f.extend(
        (
            bool(
                re.search(
                    r"бюдж|какую сумму|сколько хотите|ваша цена|сколько дадите|предлагайте|ваше предложение|почем|за сколько",
                    before,
                )
            ),
            bool(
                re.search(
                    r"нет\b|мало\b|не интерес|не отдам|без торга|дороже|дешевле|не готов|торга нет|не продам|не получится|не актуаль|не могу",
                    after,
                )
            ),
            any(
                re.search(
                    r"торг|цен[ау]|дешев|уступ|бюдж|сколько хотите|ваше предложение|наличк", norm(t)
                )
                for t in texts
            ),
            any(
                re.search(
                    r"выкуп|прода[юм]|принимаете|скуп|возьмете|сдать|оцените|купите|сколько дадите|за сколько заберете",
                    norm(t),
                )
                for t in texts
            ),
            sum(bool(re.search(r"\d", t)) for t, side in zip(texts, sides) if side),
            sum(t.number > x for t in same),
            sum(t.number > x for t in spans),
            len(pre.split()),
            len(right.split()),
            len(digits.rstrip("0")),
            x > 0 and x % 100 == 0,
            bool(re.search(r"\b(тысяч|млн|миллион|тыс|лям)", word)),
        )
    )
    for chunk in (
        left[-32:],
        right[:32],
        left[-120:],
        right[:120],
        previous,
        following,
        before,
        after,
    ):
        f.extend(bool(p.search(chunk)) for p in RX)
    local = f"^ {context(pre[-95:])} @ {context(right[:95])} $"
    around = f"< {context(previous[-100:])} > {context(following[:100])} !"
    return f, local, around

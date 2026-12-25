"""Turn number words in time periods into digits: 'fifteen days' -> '15 days'.

Used by the agent's check on policy answers and by the evaluation's grader, so both read
an answer in the same way. Only time periods change: "one of our team" stays as it is.
"""

import re
import unicodedata

UNITS: dict[str, int] = {
    word: value for value, word in enumerate(
        "one two three four five six seven eight nine".split(), start=1)
}
TEENS: dict[str, int] = {
    word: value for value, word in enumerate(
        "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), start=10)
}
TENS: dict[str, int] = {
    word: value for value, word in zip(
        range(20, 100, 10), "twenty thirty forty fifty sixty seventy eighty ninety".split())
}
SCALES: dict[str, int] = {"hundred": 100, "thousand": 1000}

_GAP = r"[\s-]+"
_UNIT, _TEEN, _TEN, _SCALE = ("(?:" + "|".join(words) + ")" for words in (UNITS, TEENS, TENS, SCALES))
_SMALL = rf"(?:{_TEN}(?:{_GAP}{_UNIT})?|{_TEEN}|{_UNIT})\b"  # 1 to 99
_NUMBER = rf"\b(?:(?:(?:{_SMALL}|a){_GAP})?{_SCALE}\b(?:{_GAP}(?:and{_GAP})?{_SMALL})?|{_SMALL})"

_ANY_NUMBER = re.compile(rf"{_NUMBER}|\b\d+\b", re.IGNORECASE)

# What may stand between two numbers of one list: "fifteen to ninety days".
_LIST_GAP = re.compile(r"(?:\s*[-,/]\s*|\s+)(?:(?:to|or|and|through)\s+)?", re.IGNORECASE)
# What may follow the last number: "days", "-day", " calendar days", " (90) days".
_TIME_UNIT = re.compile(
    r"[\s-]+(?:(?:calendar|business|working|full|whole|consecutive|more|additional|extra|further|"
    r"return|delivery|\(\d+\))[\s-]+)*(?:minute|hour|day|week|month|year)s?\b",
    re.IGNORECASE,
)


def _value(match: re.Match[str]) -> str:
    """'one hundred and twenty' -> '120'."""
    total = 0
    for word in re.findall(r"[a-z]+", match[0].lower()):
        if word in SCALES:
            total = max(total, 1) * SCALES[word]
        else:  # "a" and "and" add nothing
            total += UNITS.get(word) or TEENS.get(word) or TENS.get(word) or 0
    return str(total)


def periods_to_digits(text: str) -> str:
    """Write the number words of time periods as digits, with normal hyphens and spaces.

    Goes through the numbers from last to first. A number belongs to a period if a time unit
    follows it, or a number that does. One pattern for whole lists could take minutes on
    unusual text, because it can be split in very many ways.
    """
    text = re.sub(r"[\u2010-\u2015]", "-", unicodedata.normalize("NFKC", text))
    result = text
    next_start: int | None = None  # where the next number starts, if it belongs to a period
    for number in reversed(list(_ANY_NUMBER.finditer(text))):
        in_list = next_start is not None and _LIST_GAP.fullmatch(text, number.end(), next_start)
        if not in_list and not _TIME_UNIT.match(text, number.end()):
            next_start = None
            continue
        next_start = number.start()
        if not number[0].isdigit():
            result = result[:number.start()] + _value(number) + result[number.end():]
    return result

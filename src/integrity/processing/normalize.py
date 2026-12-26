"""Text cleaning for display, and a stricter token form for lexical comparison."""
import re
import unicodedata
from typing import List

_UNITS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
          "fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_VALUES = {**{w: i for i, w in enumerate(_UNITS)}, **{w: (i + 2) * 10 for i, w in enumerate(_TENS)}}
_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})


def normalize_text(text: str) -> str:
    """NFKC (expands ligatures), straight quotes, joined hyphenation, single spaces."""
    text = unicodedata.normalize("NFKC", text).translate(_QUOTES).replace("\u00ad", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def _words_to_digits(tokens: List[str]) -> List[str]:
    """'four point two' -> '4.2', 'twenty five' -> '25'. Simple on purpose."""
    out, i = [], 0
    while i < len(tokens):
        if tokens[i] not in _VALUES:
            out.append(tokens[i])
            i += 1
            continue
        value = _VALUES[tokens[i]]
        i += 1
        if value >= 20 and i < len(tokens) and 0 < _VALUES.get(tokens[i], 0) < 10:
            value += _VALUES[tokens[i]]
            i += 1
        number = str(value)
        if i + 1 < len(tokens) and tokens[i] == "point" and _VALUES.get(tokens[i + 1], 10) < 10:
            number += f".{_VALUES[tokens[i + 1]]}"
            i += 2
        out.append(number)
    return out


def lexical_tokens(text: str) -> List[str]:
    text = normalize_text(text).lower().replace("%", " percent ").replace("per cent", "percent")
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    return _words_to_digits(re.findall(r"\d+(?:\.\d+)?|[a-z]+(?:'[a-z]+)?", text))

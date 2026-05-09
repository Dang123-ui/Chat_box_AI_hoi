import re
import unicodedata


_WORD_RE = re.compile(r"[\w]+", flags=re.UNICODE)


def fix_mojibake(value):
    if not isinstance(value, str):
        return value
    if "Ã" not in value and "Ä" not in value and "áº" not in value and "á»" not in value:
        return value
    try:
        return value.encode("latin1").decode("utf-8")
    except UnicodeError:
        return value


def normalize_text(value):
    value = fix_mojibake(value or "")
    value = unicodedata.normalize("NFC", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def tokenize(value):
    value = normalize_text(value).lower()
    return _WORD_RE.findall(value)


def truncate_words(value, max_words=220):
    words = normalize_text(value).split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]).rstrip() + "..."

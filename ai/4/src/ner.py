"""Shared strict entity metrics, rules, BIO decoding and masking."""
import re
from corpus import CLASSES


def decode(tokens, tags):
    assert len(tokens) == len(tags)
    result = []
    prev = "O"
    for (a, b), tag in zip(tokens, tags):
        if tag != "O":
            kind = tag[2:]
            if tag.startswith("I-") and prev in ("B-" + kind, "I-" + kind):
                result[-1] = (result[-1][0], b, kind)
            else:
                result.append((a, b, kind))
        prev = tag
    return result


PATTERNS = {
    "ПОЧТА": r"(?<![\w.])[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
    "ТЕЛЕФОН": r"(?<!\d)(?:\+7|8)[ -]?\(?\d{3}\)?[ -]?\d{3}[ -]?\d{2}[ -]?\d{2}(?!\d)",
    "ИДЕНТИФИКАТОР": r"\bУЧ-\d{5}\b"
}


def rules(text):
    return sorted((m.start(), m.end(), kind) for kind, pattern in PATTERNS.items()
                  for m in re.finditer(pattern, text, re.I))


def merge(spans):
    """Union overlapping spans; prefer a rule for the label, preserve full coverage."""
    out = []
    for a, b, kind in sorted(set(spans)):
        if out and a < out[-1][1]:
            x, y, old = out.pop()
            out.append((x, max(y, b), kind if kind in PATTERNS else old))
        else:
            out.append((a, b, kind))
    return out


def hybrid(text, predictions):
    extra = rules(text)
    result = merge(list(predictions) + extra)
    return [(a, b, next((k for x, y, k in extra if x < b and y > a), kind))
            for a, b, kind in result]


def mask(text, spans):
    spans = [tuple(s) for s in spans]
    if any(not (0 <= a < b <= len(text) and k in CLASSES) for a, b, k in spans):
        raise ValueError("Invalid span")
    for a, b, kind in reversed(merge(spans)):
        text = text[:a] + "[" + kind + "]" + text[b:]
    return text


def counts(gold, pred):
    gold, pred = set(map(tuple, gold)), set(map(tuple, pred))
    return len(gold & pred), len(pred - gold), len(gold - pred)


def metrics(tp, fp, fn):
    return (tp / max(1, tp + fp), tp / max(1, tp + fn),
            2 * tp / max(1, 2 * tp + fp + fn))

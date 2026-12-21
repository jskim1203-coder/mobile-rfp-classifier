"""Prepare a notice exactly as the model saw notices in training.

The demo runs on its own, without the rest of the project, so this repeats the logic of
`transformer.short_text`, `export_colab.mask` and `inspect_raw.MOBILE_PATTERN`.
If one of those changes, change this file too and retrain.
"""

import re

MOBILE_PATTERN = re.compile(
    r"\b(smart ?phones?|cell(ular)? phones?|mobile phones?|handsets?|iphones?|android|"
    r"tablets?|ipads?|smart ?watch(es)?|wearables?|fitness trackers?|"
    r"mobile devices?|wireless devices?|"
    r"end[- ]user devices?|(?-i:EUDs?))\b",
    re.IGNORECASE,
)
EMAIL_RE = re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+")
PHONE_RE = re.compile(
    r"(?<![\d\-])(?:\+?1[\s.\-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.\-])\d{3}[\s.\-]\d{4}(?![\d\-])"
    r"|\+\d[\d\s().\-]{7,}\d"
)
OPENING, AROUND, LIMIT = 500, 200, 1700  # characters


def has_keyword(title: str, desc: str) -> bool:
    return bool(MOBILE_PATTERN.search(title or "") or MOBILE_PATTERN.search(desc or ""))


def model_text(title: str, psc: str, desc: str) -> str:
    """Title, product code, the opening, and the text around each mobile keyword."""
    desc = " ".join((desc or "").split())
    if len(desc) > LIMIT:
        spans = [(0, OPENING)]
        for m in MOBILE_PATTERN.finditer(desc):
            new = merge(spans + [(max(0, m.start() - AROUND), min(len(desc), m.end() + AROUND))])
            if sum(b - a for a, b in new) > LIMIT:
                break
            spans = new
        desc = " ... ".join(desc[a:b] for a, b in spans)
    text = f"{title or ''} | PSC {psc or 'n/a'} | {desc or '(no description)'}"
    return PHONE_RE.sub("[PHONE]", EMAIL_RE.sub("[EMAIL]", text))


def merge(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Join pieces that touch or overlap."""
    out: list[tuple[int, int]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out

from __future__ import annotations

import re
from collections.abc import Sequence

_LIST_MARKER_PATTERN = re.compile(r"(?m)^\s*\d+[.)]\s+")
_BACKTICK_PATTERN = re.compile(r"`([^`\n]+)`")
_STRAIGHT_QUOTES = str.maketrans("\u2018\u2019\u201c\u201d", "''\"\"")
_QUOTED_PATTERN = re.compile(r'"([^"\n]{3,})"')
# Commas separate words except inside numbers such as 1,000.
_TOKEN_PATTERN = re.compile(r"(?:[^\s`'\"()\[\]{}<>,;*]|(?<=\d),(?=\d))+")
_ANCHOR_SHAPES = (
    re.compile(r"\d"),
    re.compile(r"[^\W_]_[^\W_]"),
    re.compile(r"[a-z][A-Z]"),
    re.compile(r"\w\.\w{2,}|\w{2,}\.\w"),
    re.compile(r"^--\w"),
    re.compile(r"^(?:~?/|\.{1,2}/)[\w.]|/.*/"),
)


def missing_anchors(before: Sequence[str], after: Sequence[str]) -> tuple[str, ...]:
    """Return the exact identifiers, values and quotations of `before` that `after` no longer states."""
    written = straighten_quotes("\n".join(after))
    found = dict.fromkeys(anchor for text in before for anchor in _anchors(straighten_quotes(text)))
    return tuple(anchor for anchor in found if not _states(written, anchor))


def straighten_quotes(text: str):
    return text.translate(_STRAIGHT_QUOTES)


def _anchors(text: str):
    body = _LIST_MARKER_PATTERN.sub("", text)
    yield from _BACKTICK_PATTERN.findall(body)
    yield from _QUOTED_PATTERN.findall(body)
    for match in _TOKEN_PATTERN.finditer(body):
        token = match.group().rstrip(".:!?-")
        # A leading dot or dash belongs to paths such as ./run and flags such as --force.
        if not token.startswith((".", "--")):
            token = token.lstrip(":!?-")
        if any(shape.search(token) for shape in _ANCHOR_SHAPES):
            yield token


def _states(written: str, anchor: str):
    before = r"(?<![\w])(?<!\d[.,])" if anchor[0].isalnum() else ""
    after = r"(?!\w|[.,]\d)" if anchor[-1].isalnum() else ""
    return re.search(before + re.escape(anchor) + after, written) is not None

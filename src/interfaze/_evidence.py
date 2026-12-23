from __future__ import annotations

import json
import re
from collections import defaultdict
from decimal import Decimal
from typing import Any, DefaultDict, Dict, Iterator, List, NamedTuple, Optional, Tuple, Union

from openai.types.chat import ChatCompletion

from ._errors import InterfazeError
from ._types import FieldEvidence, Precontext

# "1,240.50", "$491.18" and "8.5%", but not "INV-20931" or "1.234,56".
_NUMBER = re.compile(r"([-+]?)[$€£¥₹]?(\d{1,3}(?:,\d{2,3})*,\d{3}|\d+)(\.\d+)?%?")
_SPACED_THOUSANDS = re.compile(r"[-+]?(?:[$€£¥₹]|[A-Z]{3})?\d{1,3} \d{3}(?!\d)")
# Text next to a number that changes its value: "- $ 50", "( 50 )", "50 CR", "1240 .50".
_CHANGES_NEXT = re.compile(r"(?:(?:^|\s)[-+(\u2212\u2013\u2014]\s?(?:[$€£¥₹]|[A-Z]{3})?|\d\.)$")
_CHANGES_PREVIOUS = re.compile(r"(?:(?:[$€£¥₹]|[A-Z]{3})\s?)?(?:[-)\u2212\u2013\u2014]|[CD]R\b|[.,]\s?\d)")


class _Word(NamedTuple):
    text: str
    confidence: Optional[float]
    bounds: Optional[Dict[str, Any]]
    page: Optional[int]


def _trim(text: str) -> str:
    # A leading comma stays: ",50" is a part of a number, not 50.
    return text.strip(":;").rstrip(",:;")


def _number(text: str) -> Optional[Decimal]:
    m = _NUMBER.fullmatch(text)
    return Decimal(f"{m[1]}{m[2].replace(',', '')}{m[3] or ''}") if m else None


def _one_number(left: _Word, right: _Word) -> bool:
    """Whether two words can be one number with a space, like "1 240.50", and not two table columns."""
    if not _SPACED_THOUSANDS.match(f"{left.text} {right.text}"):
        return False
    try:
        a, b = left.bounds or {}, right.bounds or {}
        return bool(b["top_left"]["x"] - a["top_right"]["x"] < b["height"])
    except KeyError:
        return True


def _may_be_partial(line: List[_Word], start: int, end: int) -> bool:
    """Whether the text next to a span can change the number at its edge."""
    before, after = line[max(start - 2, 0) : start], line[end : end + 2]
    first, last = line[start], line[end - 1]
    if _number(first.text) is not None and before:
        if _CHANGES_NEXT.search(" ".join(w.text for w in before)) or _one_number(before[-1], first):
            return True
    if _number(last.text) is not None and after:
        if _CHANGES_PREVIOUS.match(" ".join(w.text for w in after)) or _one_number(last, after[0]):
            return True
    return False


def _ocr_lines(completion: ChatCompletion) -> List[List[_Word]]:
    # `parse()` keeps precontext as untyped extras, so validate each entry here.
    entries = [Precontext.model_validate(p) for p in getattr(completion, "precontext", None) or []]
    return [
        [
            _Word(text, word.get("confidence"), word.get("bounds"), section.get("page"))
            for word in line.get("words") or []
            if (text := _trim(word.get("text") or ""))
        ]
        for entry in entries
        if entry.name == "ocr" and isinstance(entry.result, dict)
        for section in entry.result.get("sections") or []
        for line in section.get("lines") or []
    ]


def _fields(node: Any, path: str = "") -> Iterator[Tuple[str, Union[str, int, Decimal]]]:
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _fields(value, f"{path}.{key}" if path else key)
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from _fields(value, f"{path}[{i}]")
    elif node is not None and node != "" and not isinstance(node, bool):
        yield path, node


def field_evidence(completion: ChatCompletion) -> Dict[str, FieldEvidence]:
    """Look up each value of a structured answer in the OCR words, keyed by path (`items[0].price`)."""
    try:
        answer = json.loads(completion.choices[0].message.content or "", parse_float=Decimal)
    except (IndexError, ValueError, ArithmeticError):
        raise InterfazeError("`field_evidence` needs a JSON answer; set `response_format`") from None

    lines = _ocr_lines(completion)
    texts: DefaultDict[str, List[Tuple[int, int]]] = defaultdict(list)
    numbers: DefaultDict[Decimal, List[Tuple[int, int]]] = defaultdict(list)
    for row, line in enumerate(lines):
        for i, word in enumerate(line):
            texts[word.text].append((row, i))
            number = _number(word.text)
            if number is not None:
                numbers[number].append((row, i))

    def find(value: Union[str, int, Decimal]) -> FieldEvidence:
        if isinstance(value, str):
            tokens = [t for t in map(_trim, value.split()) if t]
            starts = texts.get(tokens[0], []) if tokens else []
            size = len(tokens)
            starts = [(row, i) for row, i in starts if [w.text for w in lines[row][i : i + size]] == tokens]
        else:
            starts, size = numbers.get(Decimal(value), []), 1
        partial = any(_may_be_partial(lines[row], i, i + size) for row, i in starts)
        return _evidence([lines[row][i : i + size] for row, i in starts], partial)

    result: Dict[str, FieldEvidence] = {}
    for path, value in _fields(answer):
        # {"a.b": 1, "a": {"b": 2}} gives one path for two values.
        result[path] = FieldEvidence(status="ambiguous") if path in result else find(value)
    return result


def _evidence(spans: List[List[_Word]], partial: bool) -> FieldEvidence:
    if not spans:
        return FieldEvidence(status="not_found")
    scores = [w.confidence for span in spans for w in span]
    # A word without a score leaves the field without one, so it still goes to review.
    confidence = None if None in scores else min(s for s in scores if s is not None)
    if partial or len(spans) > 1:
        return FieldEvidence(status="ambiguous", confidence=confidence)
    return FieldEvidence(
        status="matched",
        confidence=confidence,
        page=spans[0][0].page,
        bounds=[w.bounds for w in spans[0] if w.bounds is not None],
    )

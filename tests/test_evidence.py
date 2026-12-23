from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Tuple

import pytest
import respx
from conftest import MIXED_PRECONTEXT, TOOL_CALL, _chunk, completion, mock_json, mock_sse
from pydantic import BaseModel

from interfaze import AsyncInterfaze, Interfaze, InterfazeChatCompletion, InterfazeError, field_evidence

MESSAGES = [{"role": "user", "content": "x"}]
BOX = {"top_left": {"x": 1, "y": 2}, "width": 30, "height": 10}


def ocr(*words: Tuple[str, Any], page: int = 1) -> Dict[str, Any]:
    line = {"words": [{"text": t, "confidence": c, "bounds": BOX} for t, c in words]}
    return {"name": "ocr", "result": {"sections": [{"page": page, "lines": [line]}]}}


def evidence(answer: Any, *entries: Dict[str, Any]):
    body = completion(json.dumps(answer), precontext=list(entries))
    return field_evidence(InterfazeChatCompletion.model_validate(body))


RECEIPT = completion('{"total": 12.34}', precontext=[ocr(("TOTAL", 0.99), ("$12.34", 0.77), page=2)])


def assert_receipt(result: Any) -> None:
    ev = field_evidence(result)["total"]
    assert (ev.status, ev.confidence, ev.page, ev.bounds) == ("matched", 0.77, 2, [BOX])


@respx.mock
def test_create():
    mock_json(RECEIPT)
    assert_receipt(Interfaze(api_key="t").chat.completions.create(messages=MESSAGES))


@respx.mock
def test_async_create():
    mock_json(RECEIPT)
    assert_receipt(asyncio.run(AsyncInterfaze(api_key="t").chat.completions.create(messages=MESSAGES)))


@respx.mock
def test_parse_with_untyped_precontext():
    class Receipt(BaseModel):
        total: float

    mock_json(RECEIPT)
    assert_receipt(Interfaze(api_key="t").chat.completions.parse(messages=MESSAGES, response_format=Receipt))


@respx.mock
def test_stream_final_completion():
    precontext = json.dumps(RECEIPT["precontext"])
    mock_sse(
        [
            _chunk({"content": f"<precontext>{precontext}</precontext>"}),
            _chunk({"content": '{"total": 12.34}'}, finish_reason="stop"),
        ]
    )
    stream = Interfaze(api_key="t").chat.completions.stream(messages=MESSAGES)
    assert_receipt(stream.get_final_completion())


def test_multi_word_value_uses_lowest_score():
    ev = evidence({"vendor": "Ripon Paint"}, ocr(("Vendor:", 0.99), ("Ripon", 0.98), ("Paint,", 0.61)))
    assert (ev["vendor"].status, ev["vendor"].confidence, len(ev["vendor"].bounds)) == ("matched", 0.61, 2)


def test_nested_paths_skip_empty_and_boolean_fields():
    answer = {"items": [{"price": 5, "paid": True, "note": None, "sku": ""}], "tags": ["a"]}
    assert list(evidence(answer, ocr(("5", 0.9), ("a", 0.9)))) == ["items[0].price", "tags[0]"]


def test_repeated_value_is_ambiguous():
    ev = evidence({"total": 50}, ocr(("50.00", 0.99)), ocr(("50", 0.4)))["total"]
    assert (ev.status, ev.confidence, ev.page, ev.bounds) == ("ambiguous", 0.4, None, [])


@pytest.mark.parametrize(
    ("value", "text"),
    [(1240.5, "1,240.50"), (491.18, "$491.18"), (-5, "-$5"), (8.5, "8.5%"), (123456, "1,23,456"), (0, "0")],
)
def test_number_formats_match(value: float, text: str):
    assert evidence({"n": value}, ocr((text, 0.9)))["n"].status == "matched"


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (20931, "INV-20931"),
        (123, "1,23"),
        (1.234, "1.234,56"),
        (50, "(50)"),
        (1, "True"),
        ("7,618.68", "7,638.68"),
        ("Ripon Paint", "Ripon"),
        ("007", "7"),
        (":", ":"),
        (50, ",50"),
        (240.5, "1 240.50"),
    ],
)
def test_different_text_is_not_found(value: Any, text: str):
    ev = evidence({"v": value}, ocr((text, 0.9)))["v"]
    assert (ev.status, ev.confidence, ev.bounds) == ("not_found", None, [])


def test_word_without_score_gives_no_confidence():
    ev = evidence({"v": "a b"}, ocr(("a", 0.9), ("b", None)))["v"]
    assert (ev.status, ev.confidence) == ("matched", None)


@pytest.mark.parametrize(
    "precontext",
    [
        None,
        [],
        MIXED_PRECONTEXT["precontext"],
        [{"name": "ocr", "result": None}],
        [{"name": "stt", "result": "a"}],
    ],
)
def test_no_ocr_words_is_not_found(precontext: List[Any]):
    result = InterfazeChatCompletion.model_validate(completion('{"v": "a"}', precontext=precontext))
    assert field_evidence(result)["v"].status == "not_found"


@pytest.mark.parametrize("body", [completion("unsafe S1"), completion(""), TOOL_CALL, completion(choices=[])])
def test_non_json_answer_raises(body: Dict[str, Any]):
    with pytest.raises(InterfazeError, match="needs a JSON answer"):
        field_evidence(InterfazeChatCompletion.model_validate(body))


def test_value_split_across_lines_or_pages_is_not_found():
    ev = evidence({"v": "Ripon Paint"}, ocr(("Ripon", 0.99)), ocr(("Paint", 0.99), page=2))
    assert ev["v"].status == "not_found"


@pytest.mark.parametrize(
    ("value", "words"),
    [
        (240.5, ["1", "240.50"]),
        ("240.50", ["1", "240.50"]),
        (1, ["1", "240.50"]),
        (5, ["-", "5"]),
        ("50", ["(", "50", ")"]),
        (50, ["-", "$", "50"]),
        (50, ["-$", "50"]),
        (50, ["($", "50", "USD)"]),
        (50, ["-", "USD", "50"]),
        (50, ["\u2013", "50"]),
        (50, ["50", "-"]),
        (50, ["50", "CR"]),
        (1240, ["1240", ".50"]),
        (1240, ["1240", ",50"]),
        (50, ["1240.", "50"]),
        (240, ["USD1", "240"]),
    ],
)
def test_possible_part_of_a_longer_number_is_ambiguous(value: Any, words: List[str]):
    ev = evidence({"v": value}, ocr(*((w, 0.99) for w in words)))["v"]
    assert (ev.status, ev.bounds) == ("ambiguous", [])


def test_full_spaced_number_matches():
    assert evidence({"v": "1 240.50"}, ocr(("1", 0.9), ("240.50", 0.9)))["v"].status == "matched"


def test_fields_with_the_same_path_are_ambiguous():
    ev = evidence({"a.b": "zzz", "a": {"b": "ok"}}, ocr(("ok", 0.99)))
    assert (ev["a.b"].status, ev["a.b"].confidence) == ("ambiguous", None)


def test_number_too_large_for_decimal_raises():
    result = InterfazeChatCompletion.model_validate(completion('{"v": 1e9999999999999999999}'))
    with pytest.raises(InterfazeError, match="needs a JSON answer"):
        field_evidence(result)


@pytest.mark.parametrize("words", [["$", "50"], ["Total:", "50", "USD"], ["Net", "50"]])
def test_unsigned_number_matches(words: List[str]):
    assert evidence({"v": 50}, ocr(*((w, 0.9) for w in words)))["v"].status == "matched"


@pytest.mark.parametrize(("gap", "status"), [(3, "ambiguous"), (40, "matched")])
def test_numbers_in_separate_columns_are_not_one_number(gap: int, status: str):
    entry = ocr(("2", 0.9), ("168.00", 0.9))
    words = entry["result"]["sections"][0]["lines"][0]["words"]
    words[0]["bounds"] = {"top_left": {"x": 0, "y": 0}, "top_right": {"x": 8, "y": 0}, "height": 12}
    words[1]["bounds"] = {"top_left": {"x": 8 + gap, "y": 0}, "top_right": {"x": 90, "y": 0}, "height": 12}
    ev = evidence({"qty": 2, "price": 168}, entry)
    assert (ev["qty"].status, ev["price"].status) == (status, status)

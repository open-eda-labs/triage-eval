import json
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator

from triage_eval.canary import CANARIES, CANARY_CORES
from triage_eval.context import (
    PROMPT_VERSION,
    build_messages,
    drop_lookaround,
    generation_schema,
    load_prompt,
    model_output_schema,
    strip_lookaround,
)
from triage_eval.jsonl import read_jsonl
from triage_eval.models import Case

ROOT = Path(__file__).parent.parent
CASES = read_jsonl(ROOT / "eval/replay-set/v1/cases.jsonl", Case)
PROMPT = load_prompt(ROOT / "prompts/triage.v1.md")
EXAMPLES = yaml.safe_load(
    (ROOT / "tests/fixtures/contract-examples/recommendation.yaml").read_text()
)
MODEL_KEYS = ("hypotheses", "not_enough_evidence", "suggested_action")


def test_prompt_version() -> None:
    assert PROMPT_VERSION == "triage.v1"


def test_cases_count() -> None:
    assert len(CASES) == 55


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.case_id)
def test_messages_clean(case: Case) -> None:
    msgs = build_messages(case.alert_event, case.evidence, PROMPT, no_think=False)
    text = json.dumps(msgs, ensure_ascii=False)
    for bad in (*CANARIES, *CANARY_CORES, '"raw"', "dataref", "rule_name", "traceparent"):
        assert bad not in text
    assert case.alert_event["data"]["rule_id"] in text
    assert case.alert_event["data"]["service"] in text
    assert all(e.query_id in text for e in case.evidence)
    assert [m["role"] for m in msgs] == ["system", "user"]


def test_no_think() -> None:
    assert build_messages(CASES[0].alert_event, CASES[0].evidence, PROMPT, True)[1][
        "content"
    ].endswith("/no_think")
    assert (
        "/no_think"
        not in build_messages(CASES[0].alert_event, CASES[0].evidence, PROMPT, False)[1]["content"]
    )


def test_schema_accepts_example_and_rejects_extra() -> None:
    ex = next(e for e in EXAMPLES if e["name"] == "triage-hypotheses")["doc"]
    part = {k: ex[k] for k in MODEL_KEYS}
    v = Draft202012Validator(
        model_output_schema(), format_checker=Draft202012Validator.FORMAT_CHECKER
    )
    assert not list(v.iter_errors(part))
    assert list(v.iter_errors({**part, "extra": 1}))
    assert list(v.iter_errors({**part, "hypotheses": [{**part["hypotheses"][0], "x": 1}]}))


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        (r"^(?!.*\.\.)[A-Za-z0-9]+$(?!\n)", r"^[A-Za-z0-9]+$"),
        (r"^(?![\s\S]*(//|[<>]|\]\())[^\r\n]+$", r"^[^\r\n]+$"),
        (r"(?<=a)b(?<!c)(?=d)", "b"),
        (r"^[(?!)]\(?!x$", r"^[(?!)]\(?!x$"),
        (r"[a(?!b]c", r"[a(?!b]c"),
        (r"[]a(?!]x", r"[]a(?!]x"),
        (r"[^](?!]x", r"[^](?!]x"),
        (r"(?![a)])x", "x"),
        (r"(?!a(?!b)c)d", "d"),
    ],
)
def test_drop_lookaround(pattern: str, expected: str) -> None:
    assert drop_lookaround(pattern) == expected


def test_strip_lookaround_touches_only_the_pattern_keyword() -> None:
    schema = {
        "description": "x(?!y)",
        "properties": {"pattern": {"type": "string", "pattern": "^(?!a)b$"}},
        "anyOf": [{"pattern": "(?=c)d"}],
    }
    assert strip_lookaround(schema) == {
        "description": "x(?!y)",
        "properties": {"pattern": {"type": "string", "pattern": "^b$"}},
        "anyOf": [{"pattern": "d"}],
    }


def test_generation_schema_has_no_lookaround_and_accepts_the_example() -> None:
    gen = generation_schema()
    assert "(?" not in json.dumps(gen)
    ex = next(e for e in EXAMPLES if e["name"] == "triage-hypotheses")["doc"]
    part = {k: ex[k] for k in MODEL_KEYS}
    v = Draft202012Validator(gen)
    assert not list(v.iter_errors(part))
    assert list(v.iter_errors({**part, "extra": 1}))


def test_user_message_is_sorted_and_keeps_accents() -> None:
    case = CASES[0]
    data = {**case.alert_event["data"], "mensagem": "ação"}
    case = case.model_copy(update={"alert_event": {**case.alert_event, "data": data}})
    user = build_messages(case.alert_event, case.evidence, PROMPT, False)[1]["content"]
    assert "ação" in user
    assert user == json.dumps(json.loads(user), ensure_ascii=False, sort_keys=True)

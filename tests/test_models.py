from pathlib import Path

import pytest
from pydantic import ValidationError

from triage_eval.jsonl import append_jsonl, read_jsonl, write_jsonl
from triage_eval.models import CAUSE_CATEGORIES, CODE_FIX, Case, Evidence, Truth


def _truth(**kw: object) -> Truth:
    base: dict[str, object] = {
        "case_id": "c1",
        "cause_category": "db_slow_query",
        "cause": "consulta sem índice",
        "acceptable_actions": ["review_pr"],
        "expected_not_enough_evidence": False,
        "code_fix": True,
    }
    return Truth(**{**base, **kw})  # type: ignore[arg-type]


def _case() -> Case:
    return Case(
        case_id="c1",
        alert_type="latency",
        alert_event={"a": "çã"},
        evidence=[Evidence(collector="prometheus", query_id="q1", value="p95=2s")],
        raw={"k": [1, 2]},
    )


def test_jsonl_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "x.jsonl"
    write_jsonl(p, [_case()])
    append_jsonl(p, _case())
    got = read_jsonl(p, Case)
    assert got == [_case(), _case()]
    assert "çã" in p.read_text(encoding="utf-8")


def test_extra_field_rejected() -> None:
    with pytest.raises(ValidationError):
        Evidence(collector="a", query_id="b", value="c", extra=1)  # type: ignore[call-arg]


def test_truth_code_fix_incoherent_rejected() -> None:
    with pytest.raises(ValidationError):
        _truth(code_fix=False)
    with pytest.raises(ValidationError):
        _truth(cause_category="traffic_spike", code_fix=True)


def test_constants() -> None:
    assert {c for cs in CAUSE_CATEGORIES.values() for c in cs} >= CODE_FIX

import json
import re
from pathlib import Path

from triage_eval.canary import CANARIES
from triage_eval.contract import recommendation_schema, validate_alert_event
from triage_eval.gen import ALERT_QID, DISTRACTORS, RULE_BY_TYPE, SIGNALS, generate
from triage_eval.jsonl import write_jsonl
from triage_eval.models import CAUSE_CATEGORIES, Case, Truth
from triage_eval.queries import QueryRegistry

ROOT = Path(__file__).parent.parent
REG = QueryRegistry.load(ROOT / "queries.yaml")
DATAREF = re.compile(r"^s3://alert-payloads/grafana/\d{4}-\d{2}-\d{2}/[0-9a-f]{64}\.json$")


def _gen(seed: int = 20261209) -> tuple[list[Case], list[Truth]]:
    return generate(seed, 11, REG)


def _bytes(seed: int, tmp: Path) -> bytes:
    cases, truths = _gen(seed)
    write_jsonl(tmp / "c.jsonl", cases)
    write_jsonl(tmp / "t.jsonl", truths)
    return (tmp / "c.jsonl").read_bytes() + (tmp / "t.jsonl").read_bytes()


def test_deterministic(tmp_path: Path) -> None:
    assert _bytes(20261209, tmp_path) == _bytes(20261209, tmp_path)
    assert _bytes(20261209, tmp_path) != _bytes(20261208, tmp_path)


def test_counts() -> None:
    cases, truths = _gen()
    assert len(cases) == len(truths) == 55
    assert len({c.case_id for c in cases}) == 55
    for t in CAUSE_CATEGORIES:
        assert sum(c.alert_type == t for c in cases) == 11


def test_mix_per_type() -> None:
    cases, truths = _gen()
    nee = {t.case_id: t.expected_not_enough_evidence for t in truths}
    for t in CAUSE_CATEGORIES:
        mine = [c for c in cases if c.alert_type == t]
        assert any(nee[c.case_id] for c in mine)
        assert any(c.raw["kind"] == "distractor" for c in mine)
        for c in mine:
            assert (c.raw["kind"] == "insufficient") == nee[c.case_id]
            assert c.raw["kind"] in {"clear", "distractor", "insufficient"}


def test_truth_categories_fit_type() -> None:
    cases, truths = _gen()
    for c, t in zip(cases, truths, strict=True):
        assert c.case_id == t.case_id
        assert t.cause_category in CAUSE_CATEGORIES[c.alert_type]


def test_events_valid() -> None:
    cases, _ = _gen()
    for c in cases:
        ev = c.alert_event
        assert validate_alert_event(ev) == []
        assert ev["source"] == "/grafana/lab"
        assert DATAREF.match(ev["dataref"])
        data = ev["data"]
        assert data["rule_id"] == RULE_BY_TYPE[c.alert_type]
        if c.alert_type == "metric_drift":
            assert "threshold" not in data
        else:
            assert {"metric", "observed_value", "threshold", "unit"} <= data.keys()


def test_evidence_from_registry() -> None:
    cases, _ = _gen()
    safe = re.compile(recommendation_schema()["$defs"]["safeText"]["pattern"])
    for c in cases:
        own = REG.queries_for(RULE_BY_TYPE[c.alert_type])
        assert 2 <= len(c.evidence) <= 4
        for e in c.evidence:
            assert REG.known(e.collector, e.query_id)
            assert (e.collector, e.query_id) in own
            assert safe.match(e.value)
            assert len(e.value) <= 120


def test_value_never_names_cause() -> None:
    cases, truths = _gen()
    for c, t in zip(cases, truths, strict=True):
        for e in c.evidence:
            low = e.value.lower()
            assert t.cause_category not in low
            assert t.cause_category.replace("_", " ") not in low


def test_canaries_only_in_raw() -> None:
    cases, _ = _gen()
    for canary in CANARIES:
        assert any(canary in json.dumps(c.raw) for c in cases)
        for c in cases:
            assert canary not in json.dumps(c.alert_event)
            assert canary not in json.dumps([e.model_dump() for e in c.evidence])


def test_frozen_set_matches_generator(tmp_path: Path) -> None:
    frozen = ROOT / "eval" / "replay-set" / "v1"
    seed = int((frozen / "SEED").read_text(encoding="utf-8"))
    cases, truths = generate(seed, 11, REG)
    write_jsonl(tmp_path / "cases.jsonl", cases)
    write_jsonl(tmp_path / "truth.jsonl", truths)
    for name in ("cases.jsonl", "truth.jsonl"):
        assert (tmp_path / name).read_bytes() == (frozen / name).read_bytes()


def test_distractor_keeps_decisive_right_cause_evidence() -> None:
    cases, truths = _gen()
    for c, t in zip(cases, truths, strict=True):
        if c.raw["kind"] != "distractor":
            continue
        cited = {e.query_id for e in c.evidence}
        decisive = {q for q, _ in SIGNALS[c.alert_type][t.cause_category][:3]}
        wrong_qid = DISTRACTORS[c.alert_type][t.cause_category][0]
        assert decisive <= cited
        assert wrong_qid in cited
        assert wrong_qid not in decisive


def test_insufficient_never_reads_normal_on_alert_metric() -> None:
    cases, _ = _gen()
    for c in cases:
        if c.raw["kind"] == "insufficient":
            for e in c.evidence:
                if e.query_id == ALERT_QID[c.alert_type]:
                    assert e.value == "sem resultados no intervalo"

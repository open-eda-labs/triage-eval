import re
from pathlib import Path

from triage_eval.contract import recommendation_schema
from triage_eval.models import CAUSE_CATEGORIES
from triage_eval.queries import QueryRegistry

QUERIES = Path(__file__).parent.parent / "queries.yaml"


def test_query_ids_match_contract_pattern() -> None:
    defs = recommendation_schema()["$defs"]["evidenceRef"]["properties"]
    pattern = re.compile(defs["query_id"]["pattern"])
    reg = QueryRegistry.load(QUERIES)
    for rule in reg.rules():
        pairs = reg.queries_for(rule)
        assert 4 <= len(pairs) <= 6
        for _, qid in pairs:
            assert pattern.match(qid), qid


def test_one_rule_per_alert_type() -> None:
    assert len(QueryRegistry.load(QUERIES).rules()) == len(CAUSE_CATEGORIES)


def test_known() -> None:
    reg = QueryRegistry.load(QUERIES)
    collector, qid = reg.queries_for("demo-latency-p95")[0]
    assert reg.known(collector, qid)
    assert not reg.known("prometheus", "nao-existe")

import re
from pathlib import Path

from triage_eval.contract import recommendation_schema
from triage_eval.gen import RULE_BY_TYPE
from triage_eval.models import CAUSE_CATEGORIES
from triage_eval.queries import QueryRegistry

QUERIES = Path(__file__).parent.parent / "queries.yaml"


def test_query_ids_match_contract_pattern() -> None:
    defs = recommendation_schema()["$defs"]["evidenceRef"]["properties"]
    pattern = re.compile(defs["query_id"]["pattern"])
    reg = QueryRegistry.load(QUERIES)
    for rule in RULE_BY_TYPE.values():
        assert 4 <= len(reg.queries_for(rule)) <= 6
    every = {"db.system.name": {"postgresql"}, "messaging.system": {"nats"}}
    for rule in reg.rules():
        for q in reg.plan(rule, every):
            assert pattern.match(q.query_id), q.query_id


def test_one_rule_per_alert_type() -> None:
    reg = QueryRegistry.load(QUERIES)
    assert set(RULE_BY_TYPE) == set(CAUSE_CATEGORIES)
    assert set(RULE_BY_TYPE.values()) <= set(reg.rules())


def test_known() -> None:
    reg = QueryRegistry.load(QUERIES)
    collector, qid = reg.queries_for("demo-latency-p95")[0]
    assert reg.known(collector, qid)
    assert not reg.known("prometheus", "nao-existe")

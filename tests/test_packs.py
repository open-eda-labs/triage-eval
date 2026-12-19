"""Pacotes por tecnologia (agentes.md, passos 1 e 3): plano das consultas, causas e dinheiro."""

import pytest

from triage_eval import Evidence, QueryRegistry
from triage_eval.gen import ACTIONS, RULE_BY_TYPE
from triage_eval.models import CAUSE_CATEGORIES
from triage_eval.queries import MAX_EVIDENCE

REG = QueryRegistry.load_default()
PG = {"db.system.name": {"postgresql"}}
NATS = {"messaging.system": {"nats"}}


def pairs(rule_id: str, attributes: dict[str, set[str]]) -> list[tuple[str, str]]:
    return [(q.collector, q.query_id) for q in REG.plan(rule_id, attributes)]


def test_v1_rule_causes_are_the_replay_categories_and_actions() -> None:
    for atype, rule in RULE_BY_TYPE.items():
        causes = REG.causes_for(rule, [])
        assert [c.id for c in causes] == list(CAUSE_CATEGORIES[atype])
        assert all(list(c.actions) == ACTIONS[c.id] for c in causes)


def test_plan_without_attributes_is_the_rule() -> None:
    assert pairs("demo-latency-p95", {}) == REG.queries_for("demo-latency-p95")


def test_attribute_adds_pack_after_rule_queries() -> None:
    plan = pairs("demo-latency-p95", PG)
    rule = REG.queries_for("demo-latency-p95")
    assert plan[: len(rule)] == rule
    assert ("prometheus", "pg-locks-by-mode") in plan


def test_unknown_attribute_value_adds_nothing() -> None:
    assert pairs("demo-latency-p95", {"db.system.name": {"mysql"}}) == REG.queries_for(
        "demo-latency-p95"
    )


def test_plan_is_capped_and_symptom_pack_comes_before_tech_packs() -> None:
    plan = pairs("pay-recon-violation", PG | NATS)
    assert len(plan) == MAX_EVIDENCE
    assert plan[0] == ("prometheus", "recon-violations-by-rule")
    assert len(set(plan)) == len(plan)
    assert len(pairs("demo-latency-p95", PG | NATS)) == MAX_EVIDENCE


def test_pack_queries_are_known_and_have_expr() -> None:
    for q in REG.plan("pay-recon-violation", PG | NATS):
        assert REG.known(q.collector, q.query_id)
    for q in REG.plan("demo-latency-p95", PG | NATS)[6:]:
        assert q.expr


def test_causes_follow_the_evidence_packs() -> None:
    ev = [Evidence(collector="prometheus", query_id="pg-locks-by-mode", value="x")]
    ids = [c.id for c in REG.causes_for("demo-latency-p95", ev)]
    assert ids[:5] == list(CAUSE_CATEGORIES["latency"])
    assert "lock_contention" in ids
    assert "slow_consumer" not in ids


def test_money_is_symptom_and_every_cause_escalates() -> None:
    assert REG.money("pay-recon-violation")
    assert not REG.money("demo-latency-p95")
    causes = REG.causes_for("pay-recon-violation", [])
    assert causes
    assert all(list(c.actions) == ["escalate"] for c in causes)


def test_unknown_rule_raises() -> None:
    with pytest.raises(KeyError):
        REG.plan("nao-existe", {})
    with pytest.raises(KeyError):
        REG.causes_for("nao-existe", [])


def test_pack_without_known_action_is_rejected() -> None:
    bad = """
rules: [{rule_id: r, queries: [], causes: [{id: c, text: t, actions: [merge]}]}]
"""
    with pytest.raises(ValueError, match="actions"):
        QueryRegistry.parse(bad)


def test_pack_match_has_one_key() -> None:
    bad = """
rules: []
packs: [{pack: p, match: {a: b, c: d}, queries: [], causes: []}]
"""
    with pytest.raises(ValueError, match="match"):
        QueryRegistry.parse(bad)

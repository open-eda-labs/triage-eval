import json
from pathlib import Path

import httpx

import triage_eval
from triage_eval import Client, Endpoint, Evidence, QueryRegistry, load_default_prompt, triage
from triage_eval.contract import validate_recommendation
from triage_eval.jsonl import read_jsonl
from triage_eval.models import Case
from triage_eval.run import run_case

ROOT = Path(__file__).parent.parent
CASE = read_jsonl(ROOT / "eval/replay-set/v1/cases.jsonl", Case)[0]
REG = QueryRegistry.load_default()
PROMPT = load_default_prompt()


def fake(doc: dict[str, object]) -> Client:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(doc)}}]})

    return Client(Endpoint("http://x/v1", "m"), httpx.MockTransport(handler), None)


def answer(coll: str, qid: str) -> dict[str, object]:
    ev = [{"collector": coll, "query_id": qid, "value": "ok"}]
    return {
        "hypotheses": [{"cause": "Dependência lenta", "confidence": "low", "evidence": ev}],
        "not_enough_evidence": False,
        "suggested_action": {"type": "investigate", "text": "Investigar"},
    }


def call(client: Client, evidence: list[Evidence]) -> triage_eval.RunResult:
    return triage(
        CASE.alert_event,
        evidence,
        client,
        REG,
        PROMPT,
        model="m",
        no_think=False,
        response_format="none",
    )


def test_minimal_event_and_evidence_recommend() -> None:
    coll, qid = REG.queries_for(REG.rules()[0])[0]
    r = call(fake(answer(coll, qid)), [Evidence(collector=coll, query_id=qid, value="1")])
    assert r.case_id == CASE.alert_event["id"]
    assert r.recommendation["status"] == "recommended"
    assert validate_recommendation(r.recommendation) == []


def test_evidence_outside_registry_is_output_invalid() -> None:
    r = call(
        fake(answer("inventado", "nada")),
        [Evidence(collector="inventado", query_id="nada", value="1")],
    )
    assert r.recommendation["failure_reason"] == "output_invalid"


def test_run_case_keeps_case_id_not_event_id() -> None:
    case = CASE.model_copy(update={"case_id": "latency-05"})
    coll, qid = case.evidence[0].collector, case.evidence[0].query_id
    r = run_case(
        case,
        fake(answer(coll, qid)),
        REG,
        PROMPT,
        model="m",
        no_think=False,
        response_format="none",
    )
    assert (r.case_id, r.recommendation["event"]["id"]) == ("latency-05", CASE.alert_event["id"])
    assert r.recommendation["versions"]["prompt"] == "triage.v2"


def test_packaged_files_match_checkout() -> None:
    assert (ROOT / "prompts/triage.v1.md").read_text(encoding="utf-8") == PROMPT
    assert REG.rules() == QueryRegistry.load(ROOT / "queries.yaml").rules()


def test_public_exports() -> None:
    assert {
        "triage",
        "Evidence",
        "QueryRegistry",
        "Client",
        "Endpoint",
        "load_prompt",
        "PROMPT_VERSION",
    } <= set(triage_eval.__all__)


def test_failed_is_a_valid_recommendation() -> None:
    doc = triage_eval.failed(CASE.alert_event, "m", "collector_error")
    assert validate_recommendation(doc) == []
    assert (doc["status"], doc["failure_reason"]) == ("failed", "collector_error")


def run_with(
    rule_id: str, doc: dict[str, object], evidence: list[Evidence], runbook: bool = True
) -> tuple[triage_eval.RunResult, list[dict[str, str]]]:
    seen: list[list[dict[str, str]]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content)["messages"])
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(doc)}}]})

    client = Client(Endpoint("http://x/v1", "m"), httpx.MockTransport(handler), None)
    event = {**CASE.alert_event, "data": {**CASE.alert_event["data"], "rule_id": rule_id}}
    r = triage(event, evidence, client, REG, PROMPT, model="m", no_think=False,
               response_format="none", runbook=runbook)  # fmt: skip
    return r, seen[0]


def test_runbook_causes_go_to_system_message_and_bump_prompt_version() -> None:
    coll, qid = REG.queries_for("demo-latency-p95")[0]
    ev = [Evidence(collector=coll, query_id=qid, value="1")]
    r, msgs = run_with("demo-latency-p95", answer(coll, qid), ev)
    row = (
        '{"actions": ["investigate", "escalate"], "id": "slow_dependency",'
        ' "text": "Chamada de saída lenta"}'
    )
    assert msgs[0]["content"].startswith(PROMPT + "\n\nCausas do runbook")
    assert row in msgs[0]["content"]
    assert "gc_pressure" not in msgs[1]["content"]
    assert r.recommendation["versions"]["prompt"] == "triage.v2"
    assert validate_recommendation(r.recommendation) == []


def test_without_runbook_is_the_v1_prompt() -> None:
    coll, qid = REG.queries_for("demo-latency-p95")[0]
    ev = [Evidence(collector=coll, query_id=qid, value="1")]
    r, msgs = run_with("demo-latency-p95", answer(coll, qid), ev, runbook=False)
    assert msgs[0]["content"] == PROMPT
    assert r.recommendation["versions"]["prompt"] == "triage.v1"


def test_money_alert_always_escalates() -> None:
    ev = [Evidence(collector="prometheus", query_id="recon-violations-by-rule", value="2")]
    r, _ = run_with("pay-recon-violation", answer("prometheus", "recon-violations-by-rule"), ev)
    assert r.recommendation["status"] == "recommended"
    assert r.recommendation["suggested_action"]["type"] == "escalate"
    assert validate_recommendation(r.recommendation) == []


def test_money_alert_keeps_model_text_when_it_already_escalates() -> None:
    doc = answer("prometheus", "recon-violations-by-rule")
    doc["suggested_action"] = {"type": "escalate", "text": "Chamar o plantão"}
    ev = [Evidence(collector="prometheus", query_id="recon-violations-by-rule", value="2")]
    r, _ = run_with("pay-recon-violation", doc, ev)
    assert r.recommendation["suggested_action"] == {"type": "escalate", "text": "Chamar o plantão"}


def test_failed_with_runbook_reports_v2() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "não é json"}}]})

    client = Client(Endpoint("http://x/v1", "m"), httpx.MockTransport(handler), None)
    r = call(client, [])
    assert r.recommendation["status"] == "failed"
    assert r.recommendation["versions"]["prompt"] == "triage.v2"


def test_money_alert_with_malformed_action_fails_without_crash() -> None:
    doc = answer("prometheus", "recon-violations-by-rule")
    doc["suggested_action"] = "rollback"
    ev = [Evidence(collector="prometheus", query_id="recon-violations-by-rule", value="2")]
    r, _ = run_with("pay-recon-violation", doc, ev)
    assert r.recommendation["status"] == "failed"
    assert r.recommendation["suggested_action"]["type"] == "escalate"

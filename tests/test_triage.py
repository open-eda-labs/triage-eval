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

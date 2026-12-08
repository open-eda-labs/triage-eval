"""Runner do replay: uma chamada estruturada por caso, documento montado e validado sem remendos."""

import json
import re
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any, Literal

from triage_eval.context import PROMPT_VERSION, build_messages, model_output_schema
from triage_eval.contract import validate_recommendation
from triage_eval.jsonl import append_jsonl, read_jsonl
from triage_eval.llm import Client, LLMError
from triage_eval.models import Case, RunResult
from triage_eval.queries import QueryRegistry

ResponseFormat = Literal["json_schema", "json_object", "none"]

# Versão do contrato pinado (contract/PIN); o schema só fixa o padrão, não uma constante.
SCHEMA_VERSION = "0.1.0"
MODEL_KEYS = frozenset({"hypotheses", "not_enough_evidence", "suggested_action"})
FAILED_TEXT = "Saída do modelo indisponível ou fora do schema; seguir o runbook manual"
_FENCE = re.compile(r"```(?:json)?[ \t]*\n(.*?)\n?```", re.DOTALL)


def response_format_payload(fmt: ResponseFormat) -> dict[str, Any] | None:
    if fmt == "json_schema":
        schema = model_output_schema()
        return {
            "type": "json_schema",
            "json_schema": {"name": "triage", "strict": True, "schema": schema},
        }
    if fmt == "json_object":
        return {"type": "json_object"}
    return None


def _parse_model_json(text: str) -> Any:
    """JSON puro ou um único bloco cercado; qualquer outro texto em volta é inválido."""
    body = text.strip()
    m = _FENCE.fullmatch(body)
    if m:
        body = m.group(1)
    return json.loads(body)


def _base(case: Case, model: str) -> dict[str, Any]:
    ev = case.alert_event
    return {
        "kind": "triage",
        "trace_id": ev["traceparent"].split("-")[1],
        "event": {"source": ev["source"], "id": ev["id"]},
        "versions": {"schema": SCHEMA_VERSION, "prompt": PROMPT_VERSION, "model": model},
    }


def _failed(case: Case, model: str, reason: str) -> dict[str, Any]:
    return {
        **_base(case, model),
        "status": "failed",
        "failure_reason": reason,
        "hypotheses": [],
        "not_enough_evidence": False,
        "suggested_action": {"type": "escalate", "text": FAILED_TEXT},
    }


def _assemble(case: Case, registry: QueryRegistry, model: str, text: str) -> dict[str, Any]:
    try:
        part = _parse_model_json(text)
    except ValueError:
        return _failed(case, model, "output_invalid")
    if not isinstance(part, dict) or set(part) != MODEL_KEYS:
        return _failed(case, model, "output_invalid")
    allowed = {(e.collector, e.query_id) for e in case.evidence}
    hyps = part["hypotheses"]
    if not isinstance(hyps, list):
        return _failed(case, model, "output_invalid")
    for h in hyps:
        evs = h.get("evidence") if isinstance(h, dict) else None
        if not isinstance(evs, list):
            return _failed(case, model, "output_invalid")
        for ref in evs:
            coll = ref.get("collector") if isinstance(ref, dict) else None
            qid = ref.get("query_id") if isinstance(ref, dict) else None
            if not (
                isinstance(coll, str)
                and isinstance(qid, str)
                and (coll, qid) in allowed
                and registry.known(coll, qid)
            ):
                return _failed(case, model, "output_invalid")
    doc = {**_base(case, model), "status": "recommended", **part}
    if validate_recommendation(doc):
        return _failed(case, model, "output_invalid")
    return doc


def run_case(
    case: Case,
    client: Client,
    registry: QueryRegistry,
    prompt_text: str,
    *,
    model: str,
    no_think: bool,
    response_format: ResponseFormat,
    clock: Callable[[], float] = time.monotonic,
) -> RunResult:
    messages = build_messages(case, prompt_text, no_think)
    try:
        chat = client.chat(messages, response_format_payload(response_format))
    except LLMError as e:
        t0 = clock()
        doc = _failed(case, model, e.kind)
        extra = clock() - t0
        return RunResult(
            case_id=case.case_id,
            model=model,
            recommendation=doc,
            latency_s=e.latency_s + extra,
            attempts=e.attempts,
            tokens_in=None,
            tokens_out=None,
        )
    t0 = clock()
    doc = _assemble(case, registry, model, chat.text)
    extra = clock() - t0
    return RunResult(
        case_id=case.case_id,
        model=model,
        recommendation=doc,
        latency_s=chat.latency_s + extra,
        attempts=chat.attempts,
        tokens_in=chat.tokens_in,
        tokens_out=chat.tokens_out,
    )


def run_set(
    cases: list[Case],
    out_dir: Path,
    client: Client,
    registry: QueryRegistry,
    prompt_text: str,
    *,
    model: str,
    no_think: bool,
    response_format: ResponseFormat,
    set_version: str,
) -> list[RunResult]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    done = read_jsonl(results_path, RunResult) if results_path.exists() else []
    seen = {r.case_id for r in done}
    meta = {
        "model": model,
        "prompt": PROMPT_VERSION,
        "set_version": set_version,
        "date": date.today().isoformat(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, sort_keys=True) + "\n", encoding="utf-8")
    for case in cases:
        if case.case_id in seen:
            continue
        res = run_case(
            case,
            client,
            registry,
            prompt_text,
            model=model,
            no_think=no_think,
            response_format=response_format,
        )
        append_jsonl(results_path, res)
        done.append(res)
        seen.add(case.case_id)
    return done

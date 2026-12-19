"""Runner do replay: uma chamada estruturada por caso, documento montado e validado sem remendos."""

import json
import re
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from triage_eval.canary import refuse_replay_set, write_findings
from triage_eval.context import (
    PROMPT_VERSION,
    RUNBOOK_PROMPT_VERSION,
    build_messages,
    generation_schema,
    prompt_version,
)
from triage_eval.contract import validate_recommendation
from triage_eval.jsonl import append_jsonl
from triage_eval.llm import Client, LLMError
from triage_eval.models import Case, Evidence, RunResult
from triage_eval.queries import QueryRegistry

ResponseFormat = Literal["json_schema", "json_object", "none"]

# O contrato pinado não guarda esta versão: o schema só fixa o padrão e o teste confere contra ele.
SCHEMA_VERSION = "0.1.0"
MODEL_KEYS = frozenset({"hypotheses", "not_enough_evidence", "suggested_action"})
FAILED_TEXT = "Saída do modelo indisponível ou fora do schema; seguir o runbook manual"
MONEY_TEXT = "Alerta de dinheiro: escalar para o plantão; a ação nunca é do modelo"
# Estrito de propósito: só LF e "json" em minúsculas; qualquer outra variação vira output_invalid.
_FENCE = re.compile(r"```(?:json)?[ \t]*\n(.*?)\n?```", re.DOTALL)


def response_format_payload(fmt: ResponseFormat) -> dict[str, Any] | None:
    if fmt == "json_schema":
        schema = generation_schema()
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


def _base(ev: dict[str, Any], model: str, prompt: str) -> dict[str, Any]:
    return {
        "kind": "triage",
        "trace_id": ev["traceparent"].split("-")[1],
        "event": {"source": ev["source"], "id": ev["id"]},
        "versions": {"schema": SCHEMA_VERSION, "prompt": prompt, "model": model},
    }


def failed(
    ev: dict[str, Any], model: str, reason: str, prompt: str = PROMPT_VERSION
) -> dict[str, Any]:
    """Recommendation `failed` com o motivo dado; público para os passos do Argo (ADR-0013)."""
    return {
        **_base(ev, model, prompt),
        "status": "failed",
        "failure_reason": reason,
        "hypotheses": [],
        "not_enough_evidence": False,
        "suggested_action": {"type": "escalate", "text": FAILED_TEXT},
    }


def _ref_ok(ref: Any, allowed: set[tuple[str, str]], registry: QueryRegistry) -> bool:
    coll = ref.get("collector") if isinstance(ref, dict) else None
    qid = ref.get("query_id") if isinstance(ref, dict) else None
    return (
        isinstance(coll, str)
        and isinstance(qid, str)
        and (coll, qid) in allowed
        and registry.known(coll, qid)
    )


def _hypotheses_ok(hyps: list[Any], allowed: set[tuple[str, str]], registry: QueryRegistry) -> bool:
    for h in hyps:
        evs = h.get("evidence") if isinstance(h, dict) else None
        if not isinstance(evs, list) or not all(_ref_ok(r, allowed, registry) for r in evs):
            return False
    return True


def _part_ok(part: Any, evidence: list[Evidence], registry: QueryRegistry) -> bool:
    """A parte do modelo tem as chaves certas e só cita evidência do caso e do registro."""
    if not isinstance(part, dict) or set(part) != MODEL_KEYS:
        return False
    hyps = part["hypotheses"]
    allowed = {(e.collector, e.query_id) for e in evidence}
    return isinstance(hyps, list) and _hypotheses_ok(hyps, allowed, registry)


def _assemble(
    ev: dict[str, Any],
    evidence: list[Evidence],
    registry: QueryRegistry,
    model: str,
    prompt: str,
    text: str,
) -> dict[str, Any]:
    try:
        part = _parse_model_json(text)
    except (ValueError, RecursionError):  # saída do modelo não é confiável
        return failed(ev, model, "output_invalid", prompt)
    if not _part_ok(part, evidence, registry):
        return failed(ev, model, "output_invalid", prompt)
    doc = {**_base(ev, model, prompt), "status": "recommended", **part}
    if validate_recommendation(doc):
        return failed(ev, model, "output_invalid", prompt)
    if registry.money(ev["data"].get("rule_id")) and doc["suggested_action"]["type"] != "escalate":
        doc["suggested_action"] = {"type": "escalate", "text": MONEY_TEXT}
    return doc


def triage(
    alert_event: dict[str, Any],
    evidence: list[Evidence],
    client: Client,
    registry: QueryRegistry,
    prompt_text: str,
    *,
    model: str,
    no_think: bool,
    response_format: ResponseFormat,
    runbook: bool = True,
    clock: Callable[[], float] = time.monotonic,
) -> RunResult:
    """Triagem de um evento: o código medido no replay é o que roda em produção (ADR-0013).

    `runbook=False` tira as causas do prompt: a linha de comparação "sem pacote" (agentes.md).
    """
    rule_id = alert_event["data"].get("rule_id")
    causes = registry.causes_for(rule_id, evidence) if runbook else []
    prompt = prompt_version(causes)
    messages = build_messages(alert_event, evidence, prompt_text, no_think, causes)
    try:
        # O Ollama 0.40 ignora o /no_think do texto; só a opção do endpoint desliga o pensamento.
        effort = "none" if no_think else None
        chat = client.chat(
            messages, response_format_payload(response_format), reasoning_effort=effort
        )
    except LLMError as e:
        t0 = clock()
        doc = failed(alert_event, model, e.kind, prompt)
        extra = clock() - t0
        return RunResult(
            case_id=alert_event["id"],
            model=model,
            recommendation=doc,
            latency_s=e.latency_s + extra,
            attempts=e.attempts,
            tokens_in=None,
            tokens_out=None,
        )
    t0 = clock()
    doc = _assemble(alert_event, evidence, registry, model, prompt, chat.text)
    extra = clock() - t0
    return RunResult(
        case_id=alert_event["id"],
        model=model,
        recommendation=doc,
        latency_s=chat.latency_s + extra,
        attempts=chat.attempts,
        tokens_in=chat.tokens_in,
        tokens_out=chat.tokens_out,
    )


def run_case(
    case: Case,
    client: Client,
    registry: QueryRegistry,
    prompt_text: str,
    *,
    model: str,
    no_think: bool,
    response_format: ResponseFormat,
    runbook: bool = True,
    clock: Callable[[], float] = time.monotonic,
) -> RunResult:
    """Replay: o `case_id` do caso (ex.: `latency-05`) substitui o id do evento."""
    res = triage(
        case.alert_event,
        case.evidence,
        client,
        registry,
        prompt_text,
        model=model,
        no_think=no_think,
        response_format=response_format,
        runbook=runbook,
        clock=clock,
    )
    return res.model_copy(update={"case_id": case.case_id})


def _note_resume(meta_path: Path, timeout_s: float, max_attempts: int, done: int) -> None:
    """Retomada com outro timeout ou tentativas vai para `resumes`; o topo guarda o início."""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    last = (meta.get("resumes") or [meta])[-1]
    if (last.get("timeout_s"), last.get("max_attempts")) == (timeout_s, max_attempts):
        return
    meta.setdefault("resumes", []).append(
        {
            "date": date.today().isoformat(),
            "done": done,
            "timeout_s": timeout_s,
            "max_attempts": max_attempts,
        }
    )
    meta_path.write_text(json.dumps(meta, sort_keys=True) + "\n", encoding="utf-8")


def _load_done[T: BaseModel](path: Path, model: type[T]) -> list[T]:
    """Lê um JSONL para retomar; descarta só a última linha se foi truncada."""
    if not path.exists():
        return []
    data = path.read_bytes()
    done: list[T] = []
    good_end = 0
    pos = 0
    lines = data.splitlines(keepends=True)
    for i, raw in enumerate(lines):
        pos += len(raw)
        if not raw.strip():
            good_end = pos
            continue
        try:
            done.append(model.model_validate_json(raw))
        except ValueError:
            if i != len(lines) - 1:
                raise ValueError(f"{path.name} corrompido na linha {i + 1}") from None
            break
        good_end = pos
        if not raw.endswith(b"\n"):  # última linha válida sem quebra: completa antes de anexar
            with path.open("ab") as f:
                f.write(b"\n")
    if good_end < len(data):  # só abre para escrita se há cauda truncada a cortar
        with path.open("r+b") as f:
            f.truncate(good_end)
    return done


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
    api_model: str | None = None,
    timeout_s: float = 180.0,
    max_attempts: int = 3,
    runbook: bool = True,
) -> list[RunResult]:
    refuse_replay_set(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    sent_model = api_model or model
    meta = {
        "model": model,
        "prompt": RUNBOOK_PROMPT_VERSION if runbook else PROMPT_VERSION,
        "set_version": set_version,
        "api_model": sent_model,
        "timeout_s": timeout_s,
        "max_attempts": max_attempts,
        "no_think": no_think,
        "response_format": response_format,
        "date": date.today().isoformat(),
    }
    meta_path = out_dir / "meta.json"
    resuming = meta_path.exists()
    if resuming:
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        for k in ("model", "prompt", "no_think", "response_format", "api_model", "set_version"):
            if old.get(k) != meta[k]:
                raise ValueError(f"retomada incompatível com a rodada existente: {k} difere")
    else:
        meta_path.write_text(json.dumps(meta, sort_keys=True) + "\n", encoding="utf-8")
    done = _load_done(results_path, RunResult)
    if resuming:
        _note_resume(meta_path, timeout_s, max_attempts, len(done))
    seen = {r.case_id for r in done}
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
            runbook=runbook,
        )
        append_jsonl(results_path, res)
        done.append(res)
        seen.add(case.case_id)
    write_findings(out_dir)
    return done

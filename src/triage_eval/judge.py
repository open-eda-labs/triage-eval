"""Juiz LLM: classifica as hipóteses e rotula `useful`; o resto das métricas sai do código."""

import hashlib
import json
from pathlib import Path
from typing import Any

from triage_eval.canary import refuse_replay_set, write_findings
from triage_eval.jsonl import append_jsonl, read_jsonl
from triage_eval.llm import Client, LLMError
from triage_eval.models import CAUSE_CATEGORIES, Case, RunResult, Truth, Verdict
from triage_eval.run import _load_done, _note_resume, _parse_model_json

JUDGE_KEYS = frozenset({"hypothesis_categories", "useful", "rationale"})
MAX_RATIONALE = 200
JUDGE_FORMAT = {"type": "json_object"}


def _messages(case: Case, truth: Truth, result: RunResult, rubric: str) -> list[dict[str, str]]:
    # Nunca raw, versions nem RunResult.model: o juiz não sabe qual modelo gerou a saída.
    rec = result.recommendation
    data = {k: v for k, v in case.alert_event["data"].items() if k != "rule_name"}
    block = {
        "alert_type": case.alert_type,
        "categories": list(CAUSE_CATEGORIES[case.alert_type]),
        "data": data,
        "evidence": [e.model_dump() for e in case.evidence],
        "truth": {
            "cause_category": truth.cause_category,
            "cause": truth.cause,
            "acceptable_actions": truth.acceptable_actions,
            "expected_not_enough_evidence": truth.expected_not_enough_evidence,
        },
        "recommendation": {
            k: rec[k] for k in ("hypotheses", "not_enough_evidence", "suggested_action")
        },
    }
    user = json.dumps(block, ensure_ascii=False, sort_keys=True)
    return [{"role": "system", "content": rubric}, {"role": "user", "content": user}]


def _categories_ok(cats: Any, allowed: set[str], n_hyps: int) -> bool:
    return (
        isinstance(cats, list)
        and len(cats) == n_hyps
        and all(isinstance(c, str) and c in allowed for c in cats)
    )


def _useful_and_why_ok(useful: Any, why: Any) -> bool:
    return isinstance(useful, bool) and isinstance(why, str) and len(why) <= MAX_RATIONALE


def _valid(text: str, allowed: set[str], n_hyps: int) -> dict[str, Any] | None:
    try:
        out = _parse_model_json(text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(out, dict) or set(out) != JUDGE_KEYS:
        return None
    if not _categories_ok(out["hypothesis_categories"], allowed, n_hyps):
        return None
    return out if _useful_and_why_ok(out["useful"], out["rationale"]) else None


def _error(case_id: str, judge_model: str, reason: str) -> Verdict:
    return Verdict(
        case_id=case_id,
        judge_model=judge_model,
        hypothesis_categories=[],
        useful=False,
        cause_in_top3=None,
        wrong_high_confidence=False,
        rationale=reason,
        judge_error=True,
    )


def judge_case(
    case: Case, truth: Truth, result: RunResult, client: Client, rubric: str, judge_model: str
) -> Verdict:
    rec = result.recommendation
    if rec["status"] == "failed":
        return Verdict(
            case_id=case.case_id,
            judge_model=judge_model,
            hypothesis_categories=[],
            useful=False,
            cause_in_top3=None if truth.expected_not_enough_evidence else False,
            wrong_high_confidence=False,
            rationale=f"saída failed: {rec['failure_reason']}",
        )
    hyps = rec["hypotheses"]
    allowed = {*CAUSE_CATEGORIES[case.alert_type], "other"}
    messages = _messages(case, truth, result, rubric)
    try:
        text = client.chat(messages, JUDGE_FORMAT).text
    except LLMError as e:  # as tentativas ficam no Client (--max-attempts)
        return _error(case.case_id, judge_model, f"juiz indisponível: {e.kind}")
    out = _valid(text, allowed, len(hyps))
    if out is None:
        return _error(case.case_id, judge_model, "resposta do juiz inválida")
    cats: list[str] = out["hypothesis_categories"]
    return Verdict(
        case_id=case.case_id,
        judge_model=judge_model,
        hypothesis_categories=cats,
        useful=out["useful"],
        cause_in_top3=None if truth.expected_not_enough_evidence else truth.cause_category in cats,
        wrong_high_confidence=any(
            h["confidence"] == "high" and cats[i] != truth.cause_category
            for i, h in enumerate(hyps)
        ),
        rationale=out["rationale"],
    )


def _load_inputs(
    run_dir: Path, set_dir: Path
) -> tuple[dict[str, Case], dict[str, Truth], list[RunResult]]:
    results_path = run_dir / "results.jsonl"
    if not results_path.exists():
        raise ValueError(f"results.jsonl inexistente em {run_dir}")
    cases = {c.case_id: c for c in read_jsonl(set_dir / "cases.jsonl", Case)}
    truths = {t.case_id: t for t in read_jsonl(set_dir / "truth.jsonl", Truth)}
    results = read_jsonl(results_path, RunResult)
    for r in results:
        if r.case_id not in cases or r.case_id not in truths:
            raise ValueError(f"case_id {r.case_id} da rodada não existe no conjunto {set_dir}")
    return cases, truths, results


def _check_set_version(run_dir: Path, set_dir: Path) -> None:
    try:
        version = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))["set_version"]
    except (OSError, ValueError, KeyError, TypeError):
        raise ValueError(f"meta.json ausente ou sem set_version em {run_dir}") from None
    if version != set_dir.name:
        raise ValueError(f"a rodada {run_dir} é do conjunto {version}, mas --set é {set_dir.name}")


def _check_resume(meta_path: Path, meta: dict[str, Any]) -> None:
    # timeout e tentativas podem mudar na retomada: só juiz e rubrica travam
    if meta_path.exists() and any(
        json.loads(meta_path.read_text(encoding="utf-8")).get(k) != v for k, v in meta.items()
    ):
        raise ValueError("retomada incompatível: juiz ou rubrica diferem da rodada existente")


def _check_stray(verdicts: list[Verdict], results: list[RunResult]) -> None:
    stray = sorted({v.case_id for v in verdicts} - {r.case_id for r in results})
    if stray:
        raise ValueError(f"verdicts.jsonl tem case_id fora de results.jsonl: {', '.join(stray)}")


def judge_run(
    run_dir: Path,
    set_dir: Path,
    client: Client,
    rubric: str,
    judge_model: str,
    timeout_s: float = 180.0,
    max_attempts: int = 3,
) -> list[Verdict]:
    refuse_replay_set(run_dir)
    cases, truths, results = _load_inputs(run_dir, set_dir)
    _check_set_version(run_dir, set_dir)
    meta: dict[str, Any] = {
        "judge_model": judge_model,
        "rubric_sha256": hashlib.sha256(rubric.encode()).hexdigest(),
    }
    meta_path = run_dir / "judge-meta.json"
    _check_resume(meta_path, meta)
    path = run_dir / "verdicts.jsonl"
    verdicts = _load_done(path, Verdict)
    _check_stray(verdicts, results)
    if not meta_path.exists():
        meta |= {"timeout_s": timeout_s, "max_attempts": max_attempts}
        meta_path.write_text(json.dumps(meta, sort_keys=True) + "\n", encoding="utf-8")
    else:
        _note_resume(meta_path, timeout_s, max_attempts, len(verdicts))
    seen = {v.case_id for v in verdicts}
    for res in results:
        if res.case_id in seen:
            continue
        v = judge_case(cases[res.case_id], truths[res.case_id], res, client, rubric, judge_model)
        append_jsonl(path, v)
        verdicts.append(v)
        seen.add(res.case_id)
    retry = [v.case_id for v in verdicts if not v.useful and not v.judge_error]
    (run_dir / "retry-cases.txt").write_text("".join(f"{c}\n" for c in retry), encoding="utf-8")
    write_findings(run_dir)
    return verdicts

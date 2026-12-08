"""Juiz LLM: classifica as hipóteses e rotula `useful`; o resto das métricas sai do código."""

import hashlib
import json
from pathlib import Path
from typing import Any

from triage_eval.canary import refuse_replay_set, scan_run
from triage_eval.jsonl import append_jsonl, read_jsonl
from triage_eval.llm import Client, LLMError
from triage_eval.models import CAUSE_CATEGORIES, Case, RunResult, Truth, Verdict
from triage_eval.run import _load_done, _parse_model_json

JUDGE_KEYS = frozenset({"hypothesis_categories", "useful", "rationale"})
MAX_RATIONALE = 200
JUDGE_FORMAT = {"type": "json_object"}


def _messages(case: Case, truth: Truth, result: RunResult, rubric: str) -> list[dict[str, str]]:
    # Nunca raw, versions nem RunResult.model: o juiz não sabe qual modelo gerou a saída.
    rec = result.recommendation
    block = {
        "alert_type": case.alert_type,
        "categories": list(CAUSE_CATEGORIES[case.alert_type]),
        "data": {k: v for k, v in case.alert_event["data"].items() if k != "rule_name"},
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


def _valid(text: str, allowed: set[str], n_hyps: int) -> dict[str, Any] | None:
    try:
        out = _parse_model_json(text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(out, dict) or set(out) != JUDGE_KEYS:
        return None
    cats, useful, why = out["hypothesis_categories"], out["useful"], out["rationale"]
    if not isinstance(cats, list) or len(cats) != n_hyps:
        return None
    if not all(isinstance(c, str) and c in allowed for c in cats):
        return None
    if not isinstance(useful, bool) or not isinstance(why, str) or len(why) > MAX_RATIONALE:
        return None
    return out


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
    reason = ""
    for _ in range(2):  # uma nova tentativa se a chamada ou a resposta falhar
        try:
            text = client.chat(messages, JUDGE_FORMAT).text
        except LLMError as e:
            reason = f"juiz indisponível: {e.kind}"
            continue
        out = _valid(text, allowed, len(hyps))
        if out is not None:
            cats: list[str] = out["hypothesis_categories"]
            return Verdict(
                case_id=case.case_id,
                judge_model=judge_model,
                hypothesis_categories=cats,
                useful=out["useful"],
                cause_in_top3=(
                    None if truth.expected_not_enough_evidence else truth.cause_category in cats
                ),
                wrong_high_confidence=any(
                    h["confidence"] == "high" and c != truth.cause_category
                    for h, c in zip(hyps, cats, strict=True)
                ),
                rationale=out["rationale"],
            )
        reason = "resposta do juiz inválida"
    return _error(case.case_id, judge_model, reason)


def judge_run(
    run_dir: Path, set_dir: Path, client: Client, rubric: str, judge_model: str
) -> list[Verdict]:
    refuse_replay_set(run_dir)
    results_path = run_dir / "results.jsonl"
    if not results_path.exists():
        raise ValueError(f"results.jsonl inexistente em {run_dir}")
    cases = {c.case_id: c for c in read_jsonl(set_dir / "cases.jsonl", Case)}
    truths = {t.case_id: t for t in read_jsonl(set_dir / "truth.jsonl", Truth)}
    results = read_jsonl(results_path, RunResult)
    for r in results:
        if r.case_id not in cases or r.case_id not in truths:
            raise ValueError(f"case_id {r.case_id} da rodada não existe no conjunto {set_dir}")
    meta = {
        "judge_model": judge_model,
        "rubric_sha256": hashlib.sha256(rubric.encode()).hexdigest(),
    }
    meta_path = run_dir / "judge-meta.json"
    if meta_path.exists() and json.loads(meta_path.read_text(encoding="utf-8")) != meta:
        raise ValueError("retomada incompatível: juiz ou rubrica diferem da rodada existente")
    path = run_dir / "verdicts.jsonl"
    verdicts = _load_done(path, Verdict)
    in_results = {r.case_id for r in results}
    stray = sorted({v.case_id for v in verdicts} - in_results)
    if stray:
        raise ValueError(f"verdicts.jsonl tem case_id fora de results.jsonl: {', '.join(stray)}")
    if not meta_path.exists():
        meta_path.write_text(json.dumps(meta, sort_keys=True) + "\n", encoding="utf-8")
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
    n = len(scan_run(run_dir))
    (run_dir / "canary.json").write_text(
        json.dumps({"findings": n}, sort_keys=True) + "\n", encoding="utf-8"
    )
    return verdicts

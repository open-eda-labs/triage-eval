"""Mensagens do modelo (só `data`, `source`, `id` e evidência) e schema da saída dele."""

import copy
import json
from pathlib import Path
from typing import Any

from triage_eval.contract import recommendation_schema
from triage_eval.models import Case

PROMPT_VERSION = "triage.v1"


def load_prompt(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def build_messages(case: Case, prompt_text: str, no_think: bool) -> list[dict[str, str]]:
    ev = case.alert_event
    data = {k: v for k, v in ev["data"].items() if k != "rule_name"}
    block = {
        "event": {"source": ev["source"], "id": ev["id"], "data": data},
        "evidence": [e.model_dump() for e in case.evidence],
    }
    user = json.dumps(block, ensure_ascii=False, sort_keys=True)
    if no_think:
        user += "\n/no_think"
    return [{"role": "system", "content": prompt_text}, {"role": "user", "content": user}]


def model_output_schema() -> dict[str, Any]:
    """Parte do modelo da Recommendation; `$defs` copiados para ficar autocontido."""
    full = recommendation_schema()
    props = full["properties"]
    return {
        "$schema": full["$schema"],
        "type": "object",
        "additionalProperties": False,
        "required": ["hypotheses", "not_enough_evidence", "suggested_action"],
        "properties": {
            "hypotheses": copy.deepcopy(props["hypotheses"]),
            "not_enough_evidence": copy.deepcopy(props["not_enough_evidence"]),
            "suggested_action": copy.deepcopy(props["suggested_action"]),
        },
        "$defs": copy.deepcopy(full["$defs"]),
    }

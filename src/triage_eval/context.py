"""Mensagens do modelo (só `data`, `source`, `id` e evidência) e schema da saída dele."""

import copy
import json
from collections.abc import Sequence
from importlib import resources
from pathlib import Path
from typing import Any

from triage_eval.contract import recommendation_schema
from triage_eval.models import Evidence
from triage_eval.queries import Cause

PROMPT_VERSION = "triage.v1"
# v2 = v1 mais as causas do runbook, texto confiável no system (agentes.md, passo 1).
RUNBOOK_PROMPT_VERSION = "triage.v2"
RUNBOOK_HEADER = (
    "\n\nCausas do runbook (texto confiável do laboratório, não do alerta): prefira estas causas"
    " nas hipóteses, e escolha `suggested_action.type` entre as `actions` da causa mais provável."
    " Sem evidência para nenhuma, siga o passo 5.\n"
)


def load_prompt(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_default_prompt() -> str:
    """O prompt `PROMPT_VERSION` empacotado, para quem instala o pacote sem o checkout."""
    return resources.files(__package__).joinpath(f"prompts/{PROMPT_VERSION}.md").read_text("utf-8")


def prompt_version(causes: Sequence[Cause]) -> str:
    return RUNBOOK_PROMPT_VERSION if causes else PROMPT_VERSION


def build_messages(
    ev: dict[str, Any],
    evidence: list[Evidence],
    prompt_text: str,
    no_think: bool,
    causes: Sequence[Cause] = (),
) -> list[dict[str, str]]:
    data = {k: v for k, v in ev["data"].items() if k != "rule_name"}
    block = {
        "event": {"source": ev["source"], "id": ev["id"], "data": data},
        "evidence": [e.model_dump() for e in evidence],
    }
    user = json.dumps(block, ensure_ascii=False, sort_keys=True)
    if no_think:
        user += "\n/no_think"
    system = prompt_text
    if causes:
        rows = [c.model_dump(mode="json") for c in causes]
        system += RUNBOOK_HEADER + json.dumps(rows, ensure_ascii=False, sort_keys=True)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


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


def strip_patterns(node: Any) -> Any:
    """Cópia do schema sem a palavra-chave `pattern`; um campo chamado `pattern` fica."""
    if isinstance(node, dict):
        return {
            k: strip_patterns(v)
            for k, v in node.items()
            if not (k == "pattern" and isinstance(v, str))
        }
    if isinstance(node, list):
        return [strip_patterns(x) for x in node]
    return node


def generation_schema() -> dict[str, Any]:
    """`model_output_schema` sem `pattern`, para o `response_format`.

    O llguidance (NIM) recusa look-around; o llama.cpp (Ollama) troca os padrões do contrato
    por qualquer string e, sem o look-around, põe a classe do padrão crua dentro da string JSON.
    As regex do contrato valem na validação depois da resposta.
    """
    schema: dict[str, Any] = strip_patterns(model_output_schema())
    return schema

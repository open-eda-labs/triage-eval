"""Mensagens do modelo (só `data`, `source`, `id` e evidência) e schema da saída dele."""

import copy
import json
import re
from importlib import resources
from pathlib import Path
from typing import Any

from triage_eval.contract import recommendation_schema
from triage_eval.models import Evidence

PROMPT_VERSION = "triage.v1"


def load_prompt(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_default_prompt() -> str:
    """O prompt `PROMPT_VERSION` empacotado, para quem instala o pacote sem o checkout."""
    return resources.files(__package__).joinpath(f"prompts/{PROMPT_VERSION}.md").read_text("utf-8")


def build_messages(
    ev: dict[str, Any], evidence: list[Evidence], prompt_text: str, no_think: bool
) -> list[dict[str, str]]:
    data = {k: v for k, v in ev["data"].items() if k != "rule_name"}
    block = {
        "event": {"source": ev["source"], "id": ev["id"], "data": data},
        "evidence": [e.model_dump() for e in evidence],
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


_LOOKAROUND = ("(?=", "(?!", "(?<=", "(?<!")
# Átomo de regex: escape, classe `[...]` inteira (com `]` literal logo no início) ou um caractere.
_ATOM = re.compile(r"\\.|\[\^?\]?(?:\\.|[^\]\\])*\]|.", re.DOTALL)


def drop_lookaround(pattern: str) -> str:
    """Remove grupos look-around inteiros, aninhados ou não; o resto do padrão fica igual."""
    out, depth = [], 0
    for m in _ATOM.finditer(pattern):
        if depth == 0 and pattern.startswith(_LOOKAROUND, m.start()):
            depth = 1
        elif depth:
            depth += {"(": 1, ")": -1}.get(m.group(), 0)
        else:
            out.append(m.group())
    return "".join(out)


def strip_lookaround(node: Any) -> Any:
    """Cópia do schema com `drop_lookaround` em cada palavra-chave `pattern`."""
    if isinstance(node, dict):
        return {
            k: drop_lookaround(v) if k == "pattern" and isinstance(v, str) else strip_lookaround(v)
            for k, v in node.items()
        }
    if isinstance(node, list):
        return [strip_lookaround(x) for x in node]
    return node


def generation_schema() -> dict[str, Any]:
    """`model_output_schema` sem look-around, para o `response_format`.

    llguidance (NIM) recusa look-around e xgrammar (vLLM) o ignora; o schema completo
    continua valendo na validação depois da resposta.
    """
    schema: dict[str, Any] = strip_lookaround(model_output_schema())
    return schema

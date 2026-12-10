"""Mensagens do modelo (só `data`, `source`, `id` e evidência) e schema da saída dele."""

import copy
import json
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


def _token_end(p: str, i: int) -> int:
    """Fim do átomo em `i`: escape, classe `[...]` inteira ou um caractere."""
    if p[i] == "\\":
        return i + 2
    if p[i] != "[":
        return i + 1
    j = i + 1
    if p[j] == "^":
        j += 1
    if p[j] == "]":
        j += 1
    while p[j] != "]":
        j += 2 if p[j] == "\\" else 1
    return j + 1


def drop_lookaround(pattern: str) -> str:
    """Remove grupos look-around inteiros, aninhados ou não; o resto do padrão fica igual."""
    out, i = [], 0
    while i < len(pattern):
        if not pattern.startswith(_LOOKAROUND, i):
            j = _token_end(pattern, i)
            out.append(pattern[i:j])
            i = j
            continue
        depth = 0
        while True:
            if pattern[i] == "(":
                depth += 1
            elif pattern[i] == ")":
                depth -= 1
            i = _token_end(pattern, i)
            if depth == 0:
                break
    return "".join(out)


def _strip_patterns(node: Any) -> Any:
    if isinstance(node, dict):
        return {
            k: drop_lookaround(v) if k == "pattern" and isinstance(v, str) else _strip_patterns(v)
            for k, v in node.items()
        }
    if isinstance(node, list):
        return [_strip_patterns(x) for x in node]
    return node


def generation_schema() -> dict[str, Any]:
    """`model_output_schema` sem look-around, para o `response_format`.

    llguidance (NIM) recusa look-around e xgrammar (vLLM) o ignora; o schema completo
    continua valendo na validação depois da resposta.
    """
    schema: dict[str, Any] = _strip_patterns(model_output_schema())
    return schema

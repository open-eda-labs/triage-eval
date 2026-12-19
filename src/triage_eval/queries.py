"""Registro das consultas fixas por regra de alerta e dos pacotes por tecnologia (agentes.md).

A regra traz as consultas e as causas do runbook. Um pacote acrescenta consultas e causas quando
o sintoma da regra ou um atributo do OpenTelemetry do serviço casa com o `match` dele: o código
escolhe o pacote, nunca o modelo.
"""

from collections.abc import Collection, Iterable, Mapping
from importlib import resources
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field

from triage_eval.models import ActionType, Evidence

MAX_EVIDENCE = 12  # agentes.md: no máximo 12 evidências por alerta
MONEY = "money"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Query(_Model):
    collector: str
    query_id: str
    description: str
    expr: str | None = None  # consulta do coletor real; sem ela, só o coletor de fixtures responde


class Cause(_Model):
    id: str
    text: str
    actions: tuple[ActionType, ...] = Field(min_length=1)


class _Rule(_Model):
    rule_id: str
    symptom: str | None = None
    queries: list[Query]
    causes: list[Cause] = []


class _Pack(_Model):
    pack: str
    match: dict[str, str] = Field(min_length=1, max_length=1)  # `symptom` ou um atributo OTel
    queries: list[Query]
    causes: list[Cause]


class _File(_Model):
    rules: list[_Rule]
    packs: list[_Pack] = []


class QueryRegistry:
    def __init__(self, data: _File) -> None:
        self._rules = {r.rule_id: r for r in data.rules}
        self._packs = data.packs

    @classmethod
    def parse(cls, text: str) -> Self:
        return cls(_File.model_validate(yaml.safe_load(text)))

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls.parse(path.read_text(encoding="utf-8"))

    @classmethod
    def load_default(cls) -> Self:
        """O registro empacotado, para quem instala o pacote sem o checkout."""
        return cls.parse(resources.files(__package__).joinpath("queries.yaml").read_text("utf-8"))

    def rules(self) -> list[str]:
        return list(self._rules)

    def queries_for(self, rule_id: str) -> list[tuple[str, str]]:
        return [(q.collector, q.query_id) for q in self._rules[rule_id].queries]

    def money(self, rule_id: str) -> bool:
        """Alerta de dinheiro: a ação sai sempre `escalate`, imposta por código (agentes.md)."""
        return rule_id in self._rules and self._rules[rule_id].symptom == MONEY

    def _by_symptom(self, rule: _Rule) -> list[_Pack]:
        return [p for p in self._packs if rule.symptom and p.match.get("symptom") == rule.symptom]

    def plan(self, rule_id: str, attributes: Mapping[str, Collection[str]]) -> list[Query]:
        """Consultas da regra, do pacote do sintoma e dos pacotes dos atributos, até o teto.

        O pacote do sintoma vem antes dos de tecnologia: tem prioridade quando o teto corta.
        """
        rule = self._rules[rule_id]
        by_attr = [
            p
            for p in self._packs
            if any(v in attributes.get(k, ()) for k, v in p.match.items() if k != "symptom")
        ]
        packs = [*self._by_symptom(rule), *by_attr]
        seen: dict[tuple[str, str], Query] = {}
        for q in [*rule.queries, *(q for p in packs for q in p.queries)]:
            seen.setdefault((q.collector, q.query_id), q)
        return list(seen.values())[:MAX_EVIDENCE]

    def causes_for(self, rule_id: str, evidence: Iterable[Evidence]) -> list[Cause]:
        """Causas da regra, do pacote do sintoma e dos pacotes cuja consulta está na evidência."""
        rule = self._rules[rule_id]
        got = {(e.collector, e.query_id) for e in evidence}
        symptom = self._by_symptom(rule)
        packs = [
            p
            for p in self._packs
            if p in symptom or any((q.collector, q.query_id) in got for q in p.queries)
        ]
        return [*rule.causes, *(c for p in packs for c in p.causes)]

    def known(self, collector: str, query_id: str) -> bool:
        queries = [q for r in self._rules.values() for q in r.queries]
        queries += [q for p in self._packs for q in p.queries]
        return any((q.collector, q.query_id) == (collector, query_id) for q in queries)

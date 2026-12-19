"""Registro das consultas fixas (collector + query_id) por regra de alerta."""

from importlib import resources
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict


class _Query(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    collector: str
    query_id: str
    description: str


class _Rule(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    rule_id: str
    queries: list[_Query]


class _File(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    rules: list[_Rule]


class QueryRegistry:
    def __init__(self, data: _File) -> None:
        self._by_rule = {
            r.rule_id: [(q.collector, q.query_id) for q in r.queries] for r in data.rules
        }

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
        return list(self._by_rule)

    def queries_for(self, rule_id: str) -> list[tuple[str, str]]:
        return list(self._by_rule[rule_id])

    def known(self, collector: str, query_id: str) -> bool:
        return any((collector, query_id) in qs for qs in self._by_rule.values())

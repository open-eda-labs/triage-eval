"""Cópia pinada do contrato do triage-contract (ver PIN) e validação sem modelo."""

from functools import cache
from importlib import resources
from typing import Any

import yaml
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError


@cache
def _schema(name: str) -> dict[str, Any]:
    text = resources.files(__package__).joinpath(f"{name}.yaml").read_text(encoding="utf-8")
    schema: dict[str, Any] = yaml.safe_load(text)
    return schema


@cache
def _validator(name: str) -> Draft202012Validator:
    schema = _schema(name)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER)


def _message(err: ValidationError) -> str:
    # Só caminho e palavra-chave: o documento pode carregar segredos (canários).
    path = "/".join(str(p) for p in err.absolute_path)
    return f"/{path}: {err.validator}"


def _validate(name: str, doc: dict[str, Any]) -> list[str]:
    return sorted({_message(e) for e in _validator(name).iter_errors(doc)})


def validate_alert_event(doc: dict[str, Any]) -> list[str]:
    """Lista de erros do AlertEvent; vazia se válido."""
    return _validate("alert-event", doc)


def validate_recommendation(doc: dict[str, Any]) -> list[str]:
    """Lista de erros da Recommendation; vazia se válida."""
    return _validate("recommendation", doc)


def recommendation_schema() -> dict[str, Any]:
    """Schema da Recommendation (para restringir a saída do modelo)."""
    return _schema("recommendation")

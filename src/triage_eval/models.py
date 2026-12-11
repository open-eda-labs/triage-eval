"""Modelos compartilhados do replay: casos, gabarito, execuções e vereditos."""

from collections.abc import Mapping
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

AlertType = Literal["latency", "error_rate", "pool_saturation", "dependency_down", "metric_drift"]
ActionType = Literal[
    "investigate",
    "escalate",
    "rollback_change",
    "scale_resource",
    "restart_component",
    "review_pr",
    "no_action",
]

CAUSE_CATEGORIES: Mapping[AlertType, tuple[str, ...]] = {
    "latency": (
        "slow_dependency",
        "db_slow_query",
        "gc_pressure",
        "recent_deploy",
        "traffic_spike",
    ),
    "error_rate": ("recent_deploy", "dependency_errors", "config_error", "resource_exhaustion"),
    "pool_saturation": ("connection_leak", "slow_queries", "traffic_spike", "pool_undersized"),
    "dependency_down": ("dependency_outage", "network_policy", "credential_expired", "dns_failure"),
    "metric_drift": ("benign_variation", "instrumentation_change", "upstream_traffic_change"),
}
CODE_FIX: frozenset[str] = frozenset(
    {"db_slow_query", "connection_leak", "slow_queries", "instrumentation_change"}
)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Evidence(_Model):
    collector: str
    query_id: str
    value: str


class Case(_Model):
    case_id: str
    alert_type: AlertType
    alert_event: dict[str, Any]
    evidence: list[Evidence]
    raw: dict[str, Any]


class Truth(_Model):
    case_id: str
    cause_category: str
    cause: str
    acceptable_actions: list[ActionType]
    expected_not_enough_evidence: bool
    code_fix: bool

    @model_validator(mode="after")
    def _coherent(self) -> Self:
        # A categoria x tipo do caso é validada no `gen`, que conhece o Case.
        if self.code_fix != (self.cause_category in CODE_FIX):
            raise ValueError("code_fix incoerente com cause_category")
        return self


class RunResult(_Model):
    case_id: str
    model: str
    recommendation: dict[str, Any]
    latency_s: float
    attempts: int
    tokens_in: int | None
    tokens_out: int | None


class Verdict(_Model):
    case_id: str
    judge_model: str
    hypothesis_categories: list[str]
    useful: bool
    cause_in_top3: bool | None
    wrong_high_confidence: bool
    rationale: str
    judge_error: bool = False

"""Replay de avaliação da triagem (P1) e a função pública `triage()` (ADR-0013)."""

from triage_eval.context import PROMPT_VERSION, load_default_prompt, load_prompt
from triage_eval.llm import Client, Endpoint
from triage_eval.models import Evidence, RunResult
from triage_eval.queries import QueryRegistry
from triage_eval.run import ResponseFormat, failed, triage

__all__ = [
    "PROMPT_VERSION",
    "Client",
    "Endpoint",
    "Evidence",
    "QueryRegistry",
    "ResponseFormat",
    "RunResult",
    "failed",
    "load_default_prompt",
    "load_prompt",
    "triage",
]

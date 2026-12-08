import hashlib
from importlib import resources
from pathlib import Path
from typing import Any

import pytest
import yaml

from triage_eval.contract import validate_alert_event, validate_recommendation

CANARY = "CANARIO-TOKEN-tok_live_canario_0000"
EXAMPLES = Path(__file__).parent / "fixtures" / "contract-examples"
VALIDATORS = {
    "alert-event": validate_alert_event,
    "recommendation": validate_recommendation,
}


def _cases() -> list[Any]:
    cases = []
    for name in VALIDATORS:
        for item in yaml.safe_load((EXAMPLES / f"{name}.yaml").read_text(encoding="utf-8")):
            cases.append(pytest.param(name, item, id=f"{name}:{item['name']}"))
    return cases


def test_pin_matches_copy() -> None:
    contract = resources.files("triage_eval.contract")
    pin = dict(
        line.split("=", 1) for line in contract.joinpath("PIN").read_text().splitlines() if line
    )
    assert pin["commit"] == "42796d8c3a1947037f71c5cfa71c6a0ef819d57e"
    for name in VALIDATORS:
        digest = hashlib.sha256(contract.joinpath(f"{name}.yaml").read_bytes()).hexdigest()
        assert pin[f"{name}.yaml"] == digest


@pytest.mark.parametrize(("name", "item"), _cases())
def test_examples(name: str, item: dict[str, Any]) -> None:
    errors = VALIDATORS[name](item["doc"])
    assert (errors == []) == item["valid"], errors


def test_messages_do_not_echo_values() -> None:
    doc = next(
        i["doc"]
        for i in yaml.safe_load((EXAMPLES / "recommendation.yaml").read_text(encoding="utf-8"))
        if i["name"] == "triage-hypotheses"
    )
    doc["hypotheses"][0]["cause"] = f"{CANARY} veja https://exemplo.invalido/x"
    doc["extra"] = CANARY
    errors = validate_recommendation(doc)
    assert errors
    assert all(CANARY not in e and "exemplo.invalido" not in e for e in errors)

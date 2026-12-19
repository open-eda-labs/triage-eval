import json
import re
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

import triage_eval.cli as cli
from triage_eval.cli import app
from triage_eval.jsonl import read_jsonl
from triage_eval.llm import Client
from triage_eval.models import Case

ROOT = Path(__file__).parent.parent
SET = ROOT / "eval/replay-set/v1"
QUERIES = ROOT / "queries.yaml"


def test_gen_defaults_reproduce_the_frozen_set(tmp_path: Path) -> None:
    out = tmp_path / "a" / "b"
    args = ["gen", "--out", str(out), "--queries", str(QUERIES)]
    assert CliRunner().invoke(app, args).exit_code == 0
    assert CliRunner().invoke(app, args).exit_code == 0  # o diretório já existe
    for name in ("cases.jsonl", "truth.jsonl", "SEED"):
        assert (out / name).read_bytes() == (SET / name).read_bytes()
    assert (out / "SEED").read_text() == "20261208\n"


def test_gen_seed_and_per_type_options(tmp_path: Path) -> None:
    args = ["gen", "--out", str(tmp_path), "--queries", str(QUERIES)]
    assert CliRunner().invoke(app, [*args, "--seed", "7", "--per-type", "2"]).exit_code == 0
    assert (tmp_path / "SEED").read_text() == "7\n"
    assert len(read_jsonl(tmp_path / "cases.jsonl", Case)) == 10


def run_args(out: Path, *extra: str) -> list[str]:
    return [
        *("run", "--set", str(SET), "--out", str(out), "--base-url", "http://x/v1"),
        *("--model", "m", "--queries", str(QUERIES), *extra),
    ]


def test_run_defaults_and_no_think_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bodies: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(req.content.decode())
        return httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]})

    monkeypatch.setattr(
        cli,
        "Client",
        lambda ep, request_log=None: Client(ep, httpx.MockTransport(handler), request_log),
    )
    f = tmp_path / "ids.txt"
    f.write_text(read_jsonl(SET / "cases.jsonl", Case)[0].case_id)
    out = tmp_path / "novo" / "r"
    assert CliRunner().invoke(app, run_args(out, "--cases", str(f))).exit_code == 0
    assert CliRunner().invoke(app, run_args(out, "--cases", str(f))).exit_code == 0  # retoma
    meta = json.loads((out / "meta.json").read_text())
    assert (meta["no_think"], meta["response_format"]) == (False, "json_schema")
    assert meta["prompt"] == "triage.v1"  # replay v1 sem runbook por padrão: o gabarito saiu dele
    assert "Causas do runbook" not in bodies[0]
    assert "/no_think" not in bodies[0]
    assert "reasoning_effort" not in json.loads(bodies[0])
    out2 = tmp_path / "r2"
    assert CliRunner().invoke(app, run_args(out2, "--cases", str(f), "--no-think")).exit_code == 0
    assert json.loads((out2 / "meta.json").read_text())["no_think"] is True
    assert "/no_think" in bodies[-1]
    assert json.loads(bodies[-1])["reasoning_effort"] == "none"
    out3 = tmp_path / "r3"
    assert CliRunner().invoke(app, run_args(out3, "--cases", str(f), "--runbook")).exit_code == 0
    assert json.loads((out3 / "meta.json").read_text())["prompt"] == "triage.v2"
    assert "Causas do runbook" in bodies[-1]


def _plain(text: str) -> str:
    """Tira as cores ANSI: no GitHub Actions o Typer força o terminal do Rich."""
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


@pytest.mark.parametrize("option", ["--timeout", "--max-attempts"])
def test_run_and_judge_reject_zero_limits(tmp_path: Path, option: str) -> None:
    res = CliRunner().invoke(app, run_args(tmp_path / "r", option, "0"))
    assert res.exit_code == 2
    assert f"Invalid value for '{option}'" in _plain(res.stderr)
    res = CliRunner().invoke(
        app,
        [
            *("judge", "--run", str(tmp_path), "--set", str(SET)),
            *("--base-url", "http://x/v1", "--model", "j", option, "0"),
        ],
    )
    assert res.exit_code == 2
    assert f"Invalid value for '{option}'" in _plain(res.stderr)


def test_errors_go_to_stderr(tmp_path: Path) -> None:
    runner = CliRunner()
    f = tmp_path / "ids.txt"
    f.write_text("x")
    cases = [
        ["canary", "--run", str(tmp_path / "typo")],
        [
            "judge",
            "--run",
            str(tmp_path),
            "--set",
            str(SET),
            "--base-url",
            "http://x",
            "--model",
            "j",
        ],
        ["audit", "sample", "--run", str(tmp_path), "--set", str(SET)],
        ["audit", "score", "--csv", str(tmp_path / "nada.csv"), "--key", str(f)],
    ]
    for args in cases:
        res = runner.invoke(app, args)
        assert res.exit_code == 2, args
        assert res.stderr.strip(), args
        assert res.stdout == "", args


def test_run_error_goes_to_stderr_after_incompatible_resume(tmp_path: Path) -> None:
    out = tmp_path / "r"
    out.mkdir()
    (out / "meta.json").write_text(json.dumps({"model": "outro"}), encoding="utf-8")
    res = CliRunner().invoke(app, run_args(out))
    assert res.exit_code == 2
    assert "retomada incompatível" in res.stderr
    assert res.stdout == ""


def test_audit_sample_all_flag(tmp_path: Path) -> None:
    from test_audit import make_run

    run = make_run(tmp_path / "run")
    args = ["audit", "sample", "--run", str(run), "--set", str(SET), "--out-dir", str(tmp_path)]
    assert CliRunner().invoke(app, [*args, "--all"]).exit_code == 0
    assert (tmp_path / "blind-review-all.csv").exists()
    assert not (tmp_path / "blind-review.csv").exists()

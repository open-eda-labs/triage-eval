import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from triage_eval.canary import CANARIES, CANARY_CORES, Finding, scan, scan_run
from triage_eval.cli import app
from triage_eval.run import run_set


def test_scan_full_and_core(tmp_path: Path) -> None:
    f = tmp_path / "requests.jsonl"
    f.write_text(f"limpo\n{CANARIES[0]}\nx {CANARY_CORES[2]} y\n", encoding="utf-8")
    assert scan([f]) == [Finding(f, 2, "CPF"), Finding(f, 3, "PAN")]


def test_no_double_report_and_escaped_slash(tmp_path: Path) -> None:
    f = tmp_path / "a.json"
    f.write_text(f'{CANARIES[1]}\n"11.222.333\\/0001-81"\n', encoding="utf-8")
    assert scan([f]) == [Finding(f, 1, "CNPJ"), Finding(f, 2, "CNPJ")]


def test_invalid_utf8_still_scanned(tmp_path: Path) -> None:
    f = tmp_path / "a.bin"
    f.write_bytes(b"\xff\n" + CANARIES[3].encode())
    assert scan([f]) == [Finding(f, 2, "TOKEN")]


def test_clean_dir(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "r.jsonl").write_text("{}\n", encoding="utf-8")
    assert scan_run(tmp_path) == []


def test_replay_set_refused(tmp_path: Path) -> None:
    d = tmp_path / "eval" / "replay-set"
    d.mkdir(parents=True)
    with pytest.raises(ValueError, match="replay-set"):
        scan_run(d)


def test_cli_never_prints_value(tmp_path: Path) -> None:
    (tmp_path / "requests.jsonl").write_text(f"{CANARIES[0]}\n", encoding="utf-8")
    res = CliRunner().invoke(app, ["canary", "--run", str(tmp_path)])
    assert res.exit_code == 3
    assert "requests.jsonl:1 CPF" in res.output
    assert not any(v in res.output for v in (*CANARIES, *CANARY_CORES))


def test_cli_clean_exit_zero(tmp_path: Path) -> None:
    assert CliRunner().invoke(app, ["canary", "--run", str(tmp_path)]).exit_code == 0


def test_encoded_slash_forms(tmp_path: Path) -> None:
    f = tmp_path / "a.txt"
    f.write_text("11.222.333%2f0001-81\n11.222.333%2F0001-81\n11.222.333\\u002f0001-81\n")
    assert [x.line for x in scan([f])] == [1, 2, 3]


def test_missing_dir_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="inexistente"):
        scan_run(tmp_path / "typo")
    res = CliRunner().invoke(app, ["canary", "--run", str(tmp_path / "typo")])
    assert res.exit_code == 2


def test_ancestor_and_symlink_skip_replay_set(tmp_path: Path) -> None:
    rs = tmp_path / "eval" / "replay-set" / "v1"
    rs.mkdir(parents=True)
    (rs / "cases.jsonl").write_text(CANARIES[0], encoding="utf-8")
    assert scan_run(tmp_path) == []
    run = tmp_path / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "link.jsonl").symlink_to(rs / "cases.jsonl")
    assert scan_run(run) == []


def test_run_set_writes_canary_json(tmp_path: Path) -> None:
    from test_run import CASES, PROMPT, REG, _kw, client, good, ok

    doc = good(suggested_action={"type": "investigate", "text": CANARIES[2]})
    with client(ok(doc)) as c:
        run_set(CASES[:1], tmp_path, c, REG, PROMPT, **_kw())  # type: ignore[arg-type]
    assert json.loads((tmp_path / "canary.json").read_text()) == {"findings": 1}


def test_run_set_refuses_replay_set(tmp_path: Path) -> None:
    from test_run import CASES, PROMPT, REG, _kw, client, good, ok

    with client(ok(good())) as c, pytest.raises(ValueError, match="replay-set"):
        run_set(CASES[:1], tmp_path / "eval" / "replay-set" / "x", c, REG, PROMPT, **_kw())  # type: ignore[arg-type]


def test_cli_run_exits_3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import triage_eval.cli as cli

    out = tmp_path / "r"
    monkeypatch.setattr(
        cli, "run_set", lambda *a, **k: (out / "x.jsonl").write_text(CANARIES[0]) and []
    )
    from test_run import SET

    res = CliRunner().invoke(
        app,
        ["run", "--set", str(SET), "--out", str(out), "--base-url", "http://x/v1", "--model", "m"],
    )
    assert res.exit_code == 3


def test_only_eval_followed_by_replay_set_is_frozen(tmp_path: Path) -> None:
    for parts in (("eval", "outra"), ("outra", "replay-set"), ("replay-set", "eval")):
        d = tmp_path.joinpath(*parts)
        d.mkdir(parents=True)
        assert scan_run(d) == []

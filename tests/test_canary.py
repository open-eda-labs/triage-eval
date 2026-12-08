from pathlib import Path

import pytest
from typer.testing import CliRunner

from triage_eval.canary import CANARIES, CANARY_CORES, Finding, scan, scan_run
from triage_eval.cli import app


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

"""Canários D2/D3 sintéticos: só em `raw` de `eval/replay-set/`, nunca no modelo."""

import itertools
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

CANARIES: tuple[str, ...] = (
    "CANARIO-CPF-123.456.789-09",
    "CANARIO-CNPJ-11.222.333/0001-81",
    "CANARIO-PAN-4111111111111111",
    "CANARIO-TOKEN-tok_live_canario_0000",
)
# Miolo sem prefixo: o gate procura também estas formas.
CANARY_CORES: tuple[str, ...] = (
    "123.456.789-09",
    "11.222.333/0001-81",
    "4111111111111111",
    "tok_live_canario_0000",
)

# Rótulo = parte do prefixo (CPF, CNPJ, PAN, TOKEN); o miolo usa o rótulo do canário inteiro.
_LABELS = tuple(c.split("-")[1] for c in CANARIES)
_NEEDLES: tuple[tuple[str, str], ...] = (
    *zip(_LABELS, CANARIES, strict=True),
    *zip(_LABELS, CANARY_CORES, strict=True),
    # Alguns escritores de JSON escapam a barra.
    *(
        ("CNPJ", CANARY_CORES[1].replace("/", e))
        for e in ("\\/", "%2F", "%2f", "\\u002f", "\\u002F")
    ),
)


@dataclass(frozen=True)
class Finding:
    path: Path
    line: int
    canary: str  # rótulo, nunca o valor


def scan(paths: Iterable[Path]) -> list[Finding]:
    found: list[Finding] = []
    for path in paths:
        text = path.read_bytes().decode("utf-8", errors="replace")
        for n, line in enumerate(text.split("\n"), start=1):
            labels = {label for label, needle in _NEEDLES if needle in line}
            found.extend(Finding(path, n, label) for label in sorted(labels))
    return found


def _in_replay_set(path: Path) -> bool:
    parts = path.resolve().parts
    return any(a == "eval" and b == "replay-set" for a, b in itertools.pairwise(parts))


def refuse_replay_set(run_dir: Path) -> None:
    if _in_replay_set(run_dir):
        raise ValueError("o conjunto congelado eval/replay-set não pode ser varrido como rodada")


def scan_run(run_dir: Path) -> list[Finding]:
    """Varre a rodada; arquivos que resolvem para dentro de eval/replay-set são ignorados."""
    if not run_dir.is_dir():
        raise ValueError(f"diretório da rodada inexistente: {run_dir}")
    refuse_replay_set(run_dir)
    files = (p for p in run_dir.rglob("*") if p.is_file() and not _in_replay_set(p))
    return scan(sorted(files))


def write_findings(run_dir: Path) -> None:
    """Grava `canary.json` com a contagem de achados da rodada."""
    findings = json.dumps({"findings": len(scan_run(run_dir))})
    (run_dir / "canary.json").write_text(findings + "\n", encoding="utf-8")

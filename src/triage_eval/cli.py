"""CLI do triage-eval; as tasks seguintes registram os comandos aqui."""

from pathlib import Path
from typing import Annotated

import typer

from triage_eval.gen import generate
from triage_eval.jsonl import write_jsonl
from triage_eval.queries import QueryRegistry

app = typer.Typer(help="Replay de avaliação da triagem (P1).", no_args_is_help=True)


@app.callback()
def main() -> None:
    """Replay de avaliação da triagem (P1)."""


@app.command()
def gen(
    out: Annotated[Path, typer.Option(help="Diretório de saída do conjunto.")],
    seed: Annotated[int, typer.Option(help="Seed do gerador.")] = 20261208,
    per_type: Annotated[int, typer.Option(help="Casos por tipo de alerta.")] = 11,
    queries: Annotated[Path, typer.Option(help="Registro de consultas.")] = Path("queries.yaml"),
) -> None:
    """Gera cases.jsonl, truth.jsonl e SEED."""
    cases, truths = generate(seed, per_type, QueryRegistry.load(queries))
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "cases.jsonl", cases)
    write_jsonl(out / "truth.jsonl", truths)
    (out / "SEED").write_text(f"{seed}\n", encoding="utf-8")

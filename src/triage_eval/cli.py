"""CLI do triage-eval; as tasks seguintes registram os comandos aqui."""

import typer

app = typer.Typer(help="Replay de avaliação da triagem (P1).", no_args_is_help=True)


@app.callback()
def main() -> None:
    """Replay de avaliação da triagem (P1)."""

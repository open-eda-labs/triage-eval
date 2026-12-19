"""CLI do triage-eval; as tasks seguintes registram os comandos aqui."""

from pathlib import Path
from typing import Annotated

import typer

from triage_eval.audit import sample, score
from triage_eval.canary import scan_run
from triage_eval.context import PROMPT_VERSION, load_prompt
from triage_eval.gen import generate
from triage_eval.jsonl import read_jsonl, write_jsonl
from triage_eval.judge import judge_run
from triage_eval.llm import Client, Endpoint
from triage_eval.models import Case
from triage_eval.queries import QueryRegistry
from triage_eval.report import GO, NO_GO, compute, load_gates, render
from triage_eval.run import ResponseFormat, run_set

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


@app.command()
def run(
    set_dir: Annotated[Path, typer.Option("--set", help="Diretório do conjunto de replay.")],
    out: Annotated[Path, typer.Option(help="Diretório da rodada (runs/<run-id>).")],
    base_url: Annotated[str, typer.Option(help="Base da API compatível com OpenAI.")],
    model: Annotated[str, typer.Option(help="Nome lógico do modelo.")],
    api_model: Annotated[
        str | None, typer.Option(help="Id enviado à API (padrão: o mesmo de --model).")
    ] = None,
    cases: Annotated[Path | None, typer.Option(help="Arquivo com um case_id por linha.")] = None,
    no_think: Annotated[
        bool, typer.Option(help="Acrescenta /no_think ao pedido e manda reasoning_effort=none.")
    ] = False,
    response_format: Annotated[
        ResponseFormat, typer.Option(help="Formato de resposta pedido ao modelo.")
    ] = "json_schema",
    timeout: Annotated[
        float, typer.Option("--timeout", min=1, help="Timeout por requisição, em segundos.")
    ] = 180.0,
    max_attempts: Annotated[
        int, typer.Option(min=1, help="Tentativas por requisição (inclui a primeira).")
    ] = 3,
    queries: Annotated[Path, typer.Option(help="Registro de consultas.")] = Path("queries.yaml"),
    prompt: Annotated[Path, typer.Option(help="Arquivo do prompt.")] = Path(
        f"prompts/{PROMPT_VERSION}.md"
    ),
    # deviation: padrão da biblioteca (runbook ligado), medição: o gabarito do v1 saiu dos runbooks
    runbook: Annotated[
        bool, typer.Option(help="Manda as causas do runbook ao modelo (só para o replay v2).")
    ] = False,
) -> None:
    """Roda o modelo sobre o conjunto e grava results.jsonl, requests.jsonl e meta.json."""
    selected = read_jsonl(set_dir / "cases.jsonl", Case)
    if cases is not None:
        wanted = [ln.strip() for ln in cases.read_text(encoding="utf-8").splitlines() if ln.strip()]
        wanted_set = set(wanted)
        unknown = sorted(wanted_set - {c.case_id for c in selected})
        if unknown:
            raise typer.BadParameter(
                f"case_id desconhecido: {', '.join(unknown)}", param_hint="--cases"
            )
        selected = [c for c in selected if c.case_id in wanted_set]
    out.mkdir(parents=True, exist_ok=True)
    endpoint = Endpoint.from_env(base_url, api_model or model, timeout, max_attempts)
    try:
        with Client(endpoint, request_log=out / "requests.jsonl") as client:
            run_set(
                selected,
                out,
                client,
                QueryRegistry.load(queries),
                load_prompt(prompt),
                model=model,
                no_think=no_think,
                response_format=response_format,
                set_version=set_dir.name,
                api_model=api_model,
                timeout_s=timeout,
                max_attempts=max_attempts,
                runbook=runbook,
            )
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    if scan_run(out):
        raise typer.Exit(3)


@app.command()
def canary(
    run_dir: Annotated[Path, typer.Option("--run", help="Diretório da rodada (runs/<run-id>).")],
) -> None:
    """Varre a rodada atrás de canários; sai com 3 se achar algum (nunca imprime o valor)."""
    try:
        findings = scan_run(run_dir)
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    for f in findings:
        typer.echo(f"{f.path}:{f.line} {f.canary}")
    raise typer.Exit(3 if findings else 0)


@app.command()
def judge(
    run_dir: Annotated[Path, typer.Option("--run", help="Diretório da rodada (runs/<run-id>).")],
    set_dir: Annotated[Path, typer.Option("--set", help="Diretório do conjunto de replay.")],
    base_url: Annotated[str, typer.Option(help="Base da API compatível com OpenAI.")],
    model: Annotated[str, typer.Option(help="Modelo juiz.")],
    rubric: Annotated[Path, typer.Option(help="Arquivo da rubrica.")] = Path("prompts/judge.v1.md"),
    timeout: Annotated[
        float, typer.Option("--timeout", min=1, help="Timeout por requisição, em segundos.")
    ] = 180.0,
    max_attempts: Annotated[
        int, typer.Option(min=1, help="Tentativas por requisição (inclui a primeira).")
    ] = 3,
) -> None:
    """Julga results.jsonl e grava verdicts.jsonl, retry-cases.txt e judge-requests.jsonl."""
    endpoint = Endpoint.from_env(base_url, model, timeout, max_attempts)
    with Client(endpoint, request_log=run_dir / "judge-requests.jsonl") as client:
        try:
            judge_run(run_dir, set_dir, client, load_prompt(rubric), model, timeout, max_attempts)
        except ValueError as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(2) from None
    if scan_run(run_dir):
        raise typer.Exit(3)


audit = typer.Typer(help="Auditoria cega do juiz.", no_args_is_help=True)
app.add_typer(audit, name="audit")


@audit.command("sample")
def audit_sample(
    runs: Annotated[list[Path], typer.Option("--run", help="Rodada julgada (repetível).")],
    set_dir: Annotated[Path, typer.Option("--set", help="Diretório do conjunto de replay.")],
    seed: Annotated[int, typer.Option(help="Seed do sorteio.")] = 20261208,
    per_type: Annotated[int, typer.Option(help="Casos por tipo de alerta.")] = 3,
    all_cases: Annotated[
        bool, typer.Option("--all", help="Todos os casos (juiz inválido).")
    ] = False,
    out_dir: Annotated[Path, typer.Option(help="Diretório de saída.")] = Path("eval"),
) -> None:
    """Grava blind-review.csv e .key.json (com --all, blind-review-all.*)."""
    try:
        typer.echo(str(sample(runs, set_dir, seed, per_type, all_cases, out_dir)))
    except (ValueError, OSError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None


@audit.command("score")
def audit_score(
    csv_path: Annotated[Path, typer.Option("--csv", help="CSV preenchido.")] = Path(
        "eval/blind-review.csv"
    ),
    key: Annotated[Path, typer.Option(help="Chave do CSV.")] = Path("eval/blind-review.key.json"),
    gates: Annotated[Path, typer.Option(help="Limiares do G-P1.")] = Path("gates/g-p1.yaml"),
) -> None:
    """Concordância com o juiz; sai com 4 se abaixo do mínimo dos limiares em alguma coluna."""
    try:
        a = score(csv_path, key, load_gates(gates).judge_agreement_min)
    except (ValueError, OSError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    typer.echo(
        f"n={a.n} useful: {a.useful_hits}/{a.n} ({a.useful:.2f}) "
        f"cause_in_top3: {a.cause_hits}/{a.cause_n} ({a.cause_in_top3:.2f}) valid={a.valid}"
    )
    raise typer.Exit(0 if a.valid else 4)


@app.command()
def report(
    local: Annotated[Path, typer.Option(help="Rodada local julgada (runs/<id>).")],
    set_dir: Annotated[Path, typer.Option("--set", help="Diretório do conjunto de replay.")],
    out: Annotated[Path, typer.Option(help="Relatório em Markdown a gravar.")],
    retry: Annotated[Path | None, typer.Option(help="Rodada do Gemma sobre os refeitos.")] = None,
    review: Annotated[
        Path | None, typer.Option(help="CSV preenchido da auditoria de 15 casos (valida o juiz).")
    ] = None,
    key: Annotated[Path, typer.Option(help="Chave do --review.")] = Path(
        "eval/blind-review.key.json"
    ),
    labels: Annotated[
        Path | None, typer.Option(help="CSV preenchido da auditoria --all (rótulos do Rafa).")
    ] = None,
    labels_key: Annotated[Path, typer.Option(help="Chave do --labels.")] = Path(
        "eval/blind-review-all.key.json"
    ),
    gates: Annotated[Path, typer.Option(help="Limiares do G-P1.")] = Path("gates/g-p1.yaml"),
) -> None:
    """Grava o relatório do G-P1; sai com 0 se Go, 5 se repetir, 6 se No-Go (2 em erro)."""
    try:
        agreement = score(review, key, load_gates(gates).judge_agreement_min) if review else None
        rep = compute(
            local,
            retry,
            set_dir,
            agreement,
            gates,
            (review, key) if review else None,
            (labels, labels_key) if labels else None,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render(rep), encoding="utf-8")
    except (ValueError, OSError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    typer.echo(f"{rep.overall}: {out}")
    raise typer.Exit({GO: 0, NO_GO: 6}.get(rep.overall, 5))

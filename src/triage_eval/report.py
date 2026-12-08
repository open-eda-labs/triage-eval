"""Relatório do G-P1: métricas por linha (local e local + Gemma), limiares e veredicto."""

import json
import operator
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from triage_eval.audit import NO_VALUE, Agreement, _parse, _records
from triage_eval.canary import scan_run
from triage_eval.jsonl import read_jsonl
from triage_eval.models import Case, RunResult, Truth, Verdict

GO, NO_GO, REPEAT = "Go", "No-Go", "repetir"
METRICS = (
    "useful",
    "cause_in_top3",
    "wrong_high_confidence",
    "insufficient_data",
    "canaries",
    "latency_median_s",
)
LABELS = {
    "useful": "Útil",
    "cause_in_top3": "Causa no top 3",
    "wrong_high_confidence": "Errada com confiança alta",
    "insufficient_data": "Dados insuficientes",
    "canaries": "Achados de canário",
    "latency_median_s": "Mediana de latência (s)",
}
_OPS: dict[str, Callable[[Fraction, Fraction], bool]] = {
    ">=": operator.ge,
    ">": operator.gt,
    "<=": operator.le,
    "<": operator.lt,
}
Op = Literal[">=", ">", "<=", "<"]


class _G(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Threshold(_G):
    op: Op
    value: float

    @property
    def exact(self) -> Fraction:
        return Fraction(str(self.value))  # via texto: 0.6 vira 3/5, não o binário de 0.6


class MetricGate(_G):
    direction: Literal["higher_is_better", "lower_is_better"]
    go: Threshold
    no_go: Threshold

    @model_validator(mode="after")
    def _coherent(self) -> Self:
        high = self.direction == "higher_is_better"
        if (self.go.op in (">=", ">")) != high or (self.no_go.op in ("<", "<=")) != high:
            raise ValueError("operadores incoerentes com direction")
        return self


class Gates(_G):
    n_min: int
    judge_agreement_min: float
    metrics: dict[str, MetricGate]

    @model_validator(mode="after")
    def _all_metrics(self) -> Self:
        if set(self.metrics) != set(METRICS):
            raise ValueError(f"métricas do gate devem ser exatamente {', '.join(METRICS)}")
        return self


def load_gates(path: Path) -> Gates:
    try:
        return Gates.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError, ValidationError) as e:
        raise ValueError(
            f"arquivo de limiares ausente ou inválido: {path} ({type(e).__name__})"
        ) from None


def verdict(gate: MetricGate, value: Fraction) -> str:
    if _OPS[gate.go.op](value, gate.go.exact):
        return GO
    return NO_GO if _OPS[gate.no_go.op](value, gate.no_go.exact) else REPEAT


@dataclass(frozen=True)
class Metric:
    name: str
    hits: int | None  # None: valor não é fração (contagem, mediana) ou não medido
    den: int | None
    value: Fraction | None
    verdict: str | None  # None: não se aplica à linha
    note: str = ""


@dataclass(frozen=True)
class Row:
    name: str
    n: int
    metrics: tuple[Metric, ...]
    n_insufficient: bool
    verdict: str
    judge_note: str  # "", "juiz inválido" ou "rótulos do Rafa"
    decision: bool = False


@dataclass(frozen=True)
class Report:
    rows: tuple[Row, ...]
    overall: str
    canary_findings: int
    agreement: Agreement | None
    labels_used: bool
    code_fix: tuple[int, int]
    judge_errors: dict[str, list[str]]
    models: dict[str, str]
    judge_models: list[str]
    unmeasured: tuple[str, ...]
    n_min: int
    judge_problem: str = ""  # por que um juiz com concordância válida foi tratado como inválido


@dataclass(frozen=True)
class _Entry:
    useful: bool
    cause: bool | None  # None: caso sem evidência esperada, fora do denominador
    wrong_high: bool
    insufficient: bool


def _meta(run: Path, name: str) -> dict[str, str]:
    try:
        return json.loads((run / name).read_text(encoding="utf-8"))  # type: ignore[no-any-return]
    except (OSError, json.JSONDecodeError):
        raise ValueError(f"arquivo ausente ou inválido: {run / name}") from None


def _run_meta(run: Path, set_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    meta, jmeta = _meta(run, "meta.json"), _meta(run, "judge-meta.json")
    if meta.get("set_version") != set_dir.name:
        raise ValueError(
            f"a rodada {run} é do conjunto {meta.get('set_version')}, não {set_dir.name}"
        )
    if meta.get("api_model") is not None and meta.get("api_model") == jmeta.get("judge_model"):
        raise ValueError(f"o juiz de {run} é o mesmo modelo testado ({meta['api_model']})")
    return meta, jmeta


def _key(path: Path) -> dict[str, dict[str, str]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]
    except (OSError, json.JSONDecodeError):
        raise ValueError(f"chave da auditoria ausente ou inválida: {path}") from None


def _audit_problem(review: tuple[Path, Path], expected: set[Path]) -> str:
    """Vazio se a chave e as linhas auditadas cobrem exatamente as rodadas do relatório."""
    csv_path, key_path = review
    key = _key(key_path)
    ids = {row[0] for _, row in list(_records(csv_path))[1:]}
    try:
        named = {Path(k["run"]).resolve() for k in key.values()}
        audited = {Path(key[i]["run"]).resolve() for i in ids if i in key}
    except (KeyError, TypeError):
        raise ValueError(f"chave da auditoria malformada: {key_path}") from None
    if named != expected or audited != expected:
        return "a auditoria não cobre exatamente as rodadas do relatório"
    return ""


def _read[T: BaseModel](path: Path, model: type[T]) -> list[T]:
    try:
        return read_jsonl(path, model)
    except OSError:
        raise ValueError(f"arquivo ausente: {path}") from None


def _load(run: Path, truths: dict[str, Truth]) -> tuple[dict[str, RunResult], dict[str, Verdict]]:
    results = {r.case_id: r for r in _read(run / "results.jsonl", RunResult)}
    verdicts = {v.case_id: v for v in _read(run / "verdicts.jsonl", Verdict)}
    for cid in results.keys() | verdicts.keys():
        if cid not in truths:
            raise ValueError(f"case_id {cid} de {run} não existe no conjunto")
    missing = sorted(results.keys() - verdicts.keys())
    if missing:
        raise ValueError(f"{run}: resultados sem veredicto (rode judge): {', '.join(missing)}")
    return results, verdicts


def _labels(
    review: tuple[Path, Path], run: Path, judged: set[str], truths: dict[str, Truth]
) -> dict[str, tuple[bool, bool | None]] | None:
    csv_path, key_path = review
    key = _key(key_path)
    out: dict[str, tuple[bool, bool | None]] = {}
    header = False
    for line, row in _records(csv_path):
        if not header:
            header = True
            continue
        k = key.get(row[0])
        if k is None:
            continue
        try:
            k_run, cid = k["run"], k["case_id"]
        except (KeyError, TypeError):
            raise ValueError(f"chave da auditoria malformada: {row[0]}") from None
        if Path(k_run).resolve() != run.resolve() or cid not in judged:
            continue
        cause_cell = row[7]
        cause = (
            None if cause_cell.strip() == NO_VALUE else _parse(cause_cell, line, "cause_in_top3")
        )
        if cause is None and not truths[cid].expected_not_enough_evidence:
            raise ValueError(f"linha {line}: cause_in_top3 sem valor num caso com evidência")
        out[cid] = (_parse(row[6], line, "useful"), cause)
    return out if judged <= out.keys() else None


def _row(
    name: str,
    entries: list[_Entry],
    latency: float | None,
    canaries: int,
    gates: Gates,
    note: str,
    judge_ok: bool,
    cap_wrong: bool,
    decision: bool = False,
) -> Row:
    n = len(entries)
    causes = [e.cause for e in entries if e.cause is not None]
    counts = {
        "useful": (sum(e.useful for e in entries), n),
        "cause_in_top3": (sum(causes), len(causes)),
        "wrong_high_confidence": (sum(e.wrong_high for e in entries), n),
        "insufficient_data": (sum(e.insufficient for e in entries), n),
    }
    metrics: list[Metric] = []
    for m in METRICS:
        g = gates.metrics[m]
        if m in counts:
            hits, den = counts[m]
            val = Fraction(hits, den) if den else None
            v = verdict(g, val) if val is not None else REPEAT
            mnote = ""
            if m == "wrong_high_confidence" and cap_wrong:
                # só o juiz mede essa métrica; com juiz inválido ela não pode dar Go
                mnote = "juiz; não auditado"
                v = REPEAT if v == GO else v
            metrics.append(Metric(m, hits, den, val, v, mnote))
        elif m == "canaries":
            metrics.append(
                Metric(m, None, None, Fraction(canaries), verdict(g, Fraction(canaries)))
            )
        else:
            lat = None if latency is None else Fraction(latency)
            metrics.append(Metric(m, None, None, lat, None if lat is None else verdict(g, lat)))
    verdicts = {m.verdict for m in metrics}
    n_insufficient = n < gates.n_min
    if NO_GO in verdicts:
        final = NO_GO
    elif verdicts - {GO, None} or n_insufficient or not judge_ok:
        final = REPEAT
    else:
        final = GO
    return Row(name, n, tuple(metrics), n_insufficient, final, note, decision)


def compute(
    local_run: Path,
    retry_run: Path | None,
    set_dir: Path,
    agreement: Agreement | None,
    gates: Path,
    review: tuple[Path, Path] | None = None,
    labels: tuple[Path, Path] | None = None,
) -> Report:
    """Calcula o relatório do G-P1.

    `review` é o par (CSV, chave) da auditoria de 15 casos: decide a validade e precisa cobrir
    exatamente as rodadas do relatório, com o mesmo juiz e rubrica nelas; senão o juiz vale como
    inválido. `labels` é o par (CSV, chave) da auditoria `--all`: com o juiz inválido e o CSV
    cobrindo todos os casos julgados de uma rodada (local ou refeita), os rótulos do Rafa (útil e
    causa no top 3) substituem os do juiz nessa rodada, sem nunca validar o juiz. Sem cobertura
    de uma rodada, a linha que a usa não pode dar Go. A linha de decisão é "local + Gemma" (ou
    "local" sem retry); latência local e canários são portões globais.
    """
    g = load_gates(gates)
    truths = {t.case_id: t for t in _read(set_dir / "truth.jsonl", Truth)}
    cases = {c.case_id for c in _read(set_dir / "cases.jsonl", Case)}
    if cases != truths.keys():
        raise ValueError("cases.jsonl e truth.jsonl do conjunto não coincidem")
    lres, lver = _load(local_run, truths)
    rres, rver = _load(retry_run, truths) if retry_run else ({}, {})
    lmeta, ljmeta = _run_meta(local_run, set_dir)
    rmeta, rjmeta = _run_meta(retry_run, set_dir) if retry_run else ({}, {})
    if retry_run:
        try:
            allowed = set((local_run / "retry-cases.txt").read_text(encoding="utf-8").split())
        except OSError:
            raise ValueError(f"arquivo ausente: {local_run / 'retry-cases.txt'}") from None
        if extra := sorted(rres.keys() - allowed):
            raise ValueError(
                f"{retry_run} tem casos fora de retry-cases.txt da rodada local: {', '.join(extra)}"
            )
    canaries = len(scan_run(local_run)) + (len(scan_run(retry_run)) if retry_run else 0)
    judged = {c for c, v in lver.items() if not v.judge_error}
    rjudged = {c for c, v in rver.items() if not v.judge_error}

    problem = ""
    if retry_run and any(ljmeta.get(k) != rjmeta.get(k) for k in ("judge_model", "rubric_sha256")):
        problem = "o juiz ou a rubrica diferem entre a rodada local e a refeita"
    if review and not problem and agreement is not None and agreement.valid:
        expected = {local_run.resolve(), *([retry_run.resolve()] if retry_run else [])}
        problem = _audit_problem(review, expected)
    valid = agreement is not None and agreement.valid and not problem
    invalid = not valid
    llab = rlab = None
    if labels and invalid:
        llab = _labels(labels, local_run, judged, truths)
        if retry_run:
            rlab = _labels(labels, retry_run, rjudged, truths)
    local_ok = valid or llab is not None
    retry_ok = valid or rlab is not None

    def entry(res: RunResult, ver: Verdict, lab: tuple[bool, bool | None] | None) -> _Entry:
        t = truths[res.case_id]
        cause = None if t.expected_not_enough_evidence else bool(ver.cause_in_top3)
        useful = ver.useful
        if lab is not None:
            useful, cause = lab[0], (None if t.expected_not_enough_evidence else lab[1])
        return _Entry(
            useful,
            cause,
            ver.wrong_high_confidence,
            res.recommendation.get("not_enough_evidence") is True,
        )

    def lentry(c: str) -> _Entry:
        return entry(lres[c], lver[c], llab.get(c) if llab else None)

    def rentry(c: str) -> _Entry:
        return entry(rres[c], rver[c], rlab.get(c) if rlab else None)

    def note(ok: bool, used: bool, what: str) -> str:
        if used:
            return "rótulos do Rafa"
        if invalid and not ok:
            return (
                f"juiz inválido; rótulos do Rafa não cobrem {what}" if labels else "juiz inválido"
            )
        return ""

    latency = statistics.median(r.latency_s for r in lres.values()) if lres else None
    local_row = _row(
        "local",
        [lentry(c) for c in sorted(judged)],
        latency,
        canaries,
        g,
        note(local_ok, llab is not None, "a rodada local"),
        local_ok,
        invalid,
        decision=retry_run is None,
    )
    rows = [local_row]
    if retry_run:
        comb_ids = sorted({c for c in judged if c not in rres} | rjudged)
        both = local_ok and retry_ok
        rows.append(
            _row(
                "local + Gemma",
                [rentry(c) if c in rres else lentry(c) for c in comb_ids],
                None,
                canaries,
                g,
                note(both, llab is not None and rlab is not None, "os casos refeitos")
                if invalid
                else "",
                both,
                invalid,
                decision=True,
            )
        )
        rows.append(
            _row(
                "Gemma (casos refeitos)",
                [rentry(c) for c in sorted(rjudged)],
                None,
                canaries,
                g,
                note(retry_ok, rlab is not None, "os casos refeitos"),
                retry_ok,
                invalid,
            )
        )
    nee_false = [t for t in truths.values() if not t.expected_not_enough_evidence]
    models = {"local": lmeta["model"]}
    judge_models = {ljmeta["judge_model"]}
    if retry_run:
        models["retry"] = rmeta["model"]
        judge_models.add(rjmeta["judge_model"])
    errors = {"local": sorted(c for c, v in lver.items() if v.judge_error)}
    if retry_run:
        errors["retry"] = sorted(c for c, v in rver.items() if v.judge_error)
    unmeasured = ["Baseline de MTTI (sem medição de tempo humano).", "Injeção real (D-35)."]
    if not models["local"].startswith("qwen3"):
        unmeasured.append("`qwen3:4b` local (a rodada local não usou qwen3).")
    decision = next(r for r in rows if r.decision)
    lat_verdict = next(m.verdict for m in local_row.metrics if m.name == "latency_median_s")
    if canaries or NO_GO in (decision.verdict, lat_verdict):
        overall = NO_GO
    elif decision.verdict == GO and lat_verdict == GO:
        overall = GO
    else:
        overall = REPEAT
    return Report(
        tuple(rows),
        overall,
        canaries,
        agreement,
        llab is not None,
        (sum(t.code_fix for t in nee_false), len(nee_false)),
        errors,
        models,
        sorted(judge_models),
        tuple(unmeasured),
        g.n_min,
        problem,
    )


def _fmt(m: Metric) -> str:
    if m.value is None:
        return "n/d"
    if m.name == "canaries":
        text = str(int(m.value))
    elif m.name == "latency_median_s":
        text = f"{float(m.value):.1f}"
    else:
        text = f"{float(m.value):.3f} ({m.hits}/{m.den})"
    text = f"{text} {m.verdict}" if m.verdict else text
    return f"{text} ({m.note})" if m.note else text


def render(report: Report) -> str:
    out = [
        "# Relatório do replay (G-P1)",
        "",
        f"**Veredicto geral: {report.overall}**",
        "",
        "## Métricas",
        "",
    ]
    for r in report.rows:
        flags = [f for f in (r.judge_note, "n insuficiente" if r.n_insufficient else "") if f]
        extra = f" ({'; '.join(flags)})" if flags else ""
        role = "linha de decisão" if r.decision else "informativa"
        out += [
            f"### {r.name}: {r.verdict} [{role}]{extra}",
            "",
            f"n = {r.n} (mínimo {report.n_min})",
            "",
        ]
        out += ["| Métrica | Valor e veredicto |", "|---|---|"]
        out += [f"| {LABELS[m.name]} | {_fmt(m)} |" for m in r.metrics]
        out.append("")
    out += [f"Achados de canário (soma dos runs): {report.canary_findings}", ""]
    if len(report.rows) > 1:
        out += [
            "Atenção: o conjunto refeito é escolhido pelo juiz (saída `failed` ou julgada não "
            "útil), o que a produção não pode fazer. A linha combinada é, portanto, um limite "
            "superior; a linha `local` é o que roda sem o juiz. Latência local e canários valem "
            "como portões globais sobre a linha de decisão.",
            "",
        ]
    out += ["## Juiz", "", f"Modelos: {', '.join(report.judge_models)}"]
    a = report.agreement
    if a is None:
        out.append("Concordância: não medida (juiz sem validação).")
    else:
        out.append(
            f"Concordância (n={a.n}): útil {a.useful:.2f}, causa no top 3 {a.cause_in_top3:.2f};"
            f" {'válido' if a.valid else 'inválido'}."
        )
    if report.judge_problem:
        out.append(f"Juiz tratado como inválido: {report.judge_problem}.")
    if report.labels_used:
        out.append("Rótulos do Rafa substituem os do juiz nas rodadas que o CSV cobre por inteiro.")
    out += ["", "## Modelos testados", ""]
    out += [f"- {k}: {v}" for k, v in report.models.items()]
    hits, den = report.code_fix
    out += ["", "## Correção em código (Q-09)", ""]
    out.append(f"code_fix entre casos com gabarito de causa: {hits}/{den}")
    out += ["", "## Casos com erro do juiz (fora dos denominadores)", ""]
    for k, ids in report.judge_errors.items():
        out.append(f"- {k}: {', '.join(ids) if ids else 'nenhum'}")
    out += ["", "## Não medido", ""]
    out += [f"- {u}" for u in report.unmeasured]
    return "\n".join(out) + "\n"

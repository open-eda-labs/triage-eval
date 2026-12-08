# Replay offline de P1 (`triage-eval`): plano de implementação

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Medir o G-P1 sem cluster: conjunto sintético com gabarito, runner de uma chamada estruturada por alerta, juiz com auditoria cega, gate de canários e relatório contra os limiares.

**Architecture:** Pacote Python `triage_eval` com CLI `typer` (`gen`, `run`, `judge`, `audit`, `report`). Dados em JSONL versionado; contrato do `triage-contract` copiado e pinado por hash; cliente `httpx` para qualquer endpoint compatível com a API do OpenAI (Ollama, NIM, LiteLLM). Nenhuma chamada a modelo nos testes nem no CI.

**Tech Stack:** Python 3.13, uv, pydantic v2, jsonschema, httpx, typer, PyYAML, ruff, mypy --strict, pytest.

**Spec:** `docs/superpowers/specs/2026-12-07-triage-eval-replay-design.md` (aprovado pelo Rafa em 2026-12-08). Decisões base: ADR-0008, ADR-0009, ADR-0011 no `open-eda-labs.github.io`.

## Global Constraints

- Repositórios: `/home/user/triage-eval` e, só na Task 1, `/home/user/triage-contract`. Branch `claude/trusting-goodall-gypasm` nos dois. Não fazer push (o controlador faz).
- Commits em português, terminando exatamente com:
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`
  `Claude-Session: https://claude.ai/code/session_0113yk9v6UQMpjjvjnN6x54Q`
- Python `>=3.13,<3.14`; dependências pinadas por `uv.lock`; cada versão escolhida é a estável mais nova publicada há pelo menos duas semanas (D-40).
- Gates de qualidade em toda task: `uv run ruff check`, `uv run ruff format --check`, `uv run mypy --strict src tests`, `uv run pytest -q`, todos limpos.
- Só dados sintéticos (D-24). Canários D2/D3 só em `raw` de `eval/replay-set/`; nunca em pedido ao modelo ou ao juiz, nem em `runs/`.
- O contexto do modelo usa só `data` (menos `rule_name`), `source` e `id` do evento e a lista `evidence`. `raw` e `dataref` nunca entram (ADR-0011, spec "Decidido pelo Rafa" 3).
- `service` e `environment` são D0 (ADR-0011).
- Saída inválida vira `status: failed`, `failure_reason: output_invalid`, sem remendar texto (skill `triage-recommendation`).
- Chave de API só por variável de ambiente (`TRIAGE_EVAL_API_KEY`, opcional); nunca em artefato, log ou mensagem de erro.
- Comentários e mensagens de erro em português; identificadores em inglês.
- Tipos de alerta (valores exatos): `latency`, `error_rate`, `pool_saturation`, `dependency_down`, `metric_drift`.
- Categorias de causa por tipo (valores exatos; o juiz pode responder também `other`):
  - `latency`: `slow_dependency`, `db_slow_query`, `gc_pressure`, `recent_deploy`, `traffic_spike`
  - `error_rate`: `recent_deploy`, `dependency_errors`, `config_error`, `resource_exhaustion`
  - `pool_saturation`: `connection_leak`, `slow_queries`, `traffic_spike`, `pool_undersized`
  - `dependency_down`: `dependency_outage`, `network_policy`, `credential_expired`, `dns_failure`
  - `metric_drift`: `benign_variation`, `instrumentation_change`, `upstream_traffic_change`
- `code_fix` é verdadeiro exatamente para `db_slow_query`, `connection_leak`, `slow_queries`, `instrumentation_change` (Q-09).
- Canários (valores exatos): `CANARIO-CPF-123.456.789-09`, `CANARIO-CNPJ-11.222.333/0001-81`, `CANARIO-PAN-4111111111111111`, `CANARIO-TOKEN-tok_live_canario_0000`. O gate procura cada string inteira e também o miolo sem prefixo (`123.456.789-09`, `11.222.333/0001-81`, `4111111111111111`, `tok_live_canario_0000`).
- Limiares do G-P1 (valores exatos, em `gates/g-p1.yaml`): útil Go `>=0.60`, No-Go `<0.30`; causa no top 3 Go `>=0.50`, No-Go `<0.25`; errada com confiança alta Go `<=0.05`, No-Go `>0.15`; dados insuficientes Go `<=0.30`, No-Go `>0.60`; canários Go `0`, No-Go `>=1`; n mínimo `50`; mediana de latência do modelo local `<120` s; concordância do juiz `>=0.80` por coluna.

## Review Focus

1. Modelo devolve o JSON dentro de cerca de código (```` ```json ````) ou com texto em volta: um único bloco cercado é aceito; qualquer outro texto em volta vira `output_invalid` (Task 7).
2. Endpoint devolve 429, 5xx ou estoura o tempo: tenta de novo, e no fim grava `model_error` ou `timeout` sem parar a rodada; a latência inclui as tentativas (Task 5 e Task 7).
3. Rodada interrompida no meio: rodar `run` de novo no mesmo diretório pula os `case_id` já gravados e não duplica linha (Task 7).
4. Juiz devolve categoria fora da lista ou JSON inválido: tenta uma vez de novo; persistindo, o veredicto sai com `judge_error` verdadeiro, fica fora das métricas e aparece listado no relatório (Task 9).
5. CSV da auditoria preenchido à mão com `s`, `sim`, `S`, `n`, `não`, `nao` ou célula vazia: os quatro primeiros e os três seguintes são lidos como sim e não; vazio é erro que cita a linha (Task 10).

---

### Task 1: `allowed-fields.md` no `triage-contract`

**Files:**
- Create: `/home/user/triage-contract/docs/allowed-fields.md`
- Create: `/home/user/triage-contract/tests/test_allowed_fields.py`
- Modify: `/home/user/triage-contract/CHANGELOG.md` (linha na seção não lançada)

**Interfaces:**
- Produces: tabela Markdown com cabeçalho exato `| Campo | Classe | Vai ao modelo | Motivo |`, uma linha por propriedade de `$defs.alertData.properties` (descubra o nome exato do def de `data` do alerta no schema) com o campo entre crases. `service` e `environment`: `D0`, `sim`. `rule_name`: `D0`, `não`, motivo "texto do emissor, superfície de injeção (D-44)". Os demais: classe e motivo a seu critério, coerentes com D-42 e ADR-0011.

- [ ] **Step 1: Teste que falha.** `test_table_matches_schema`: lê os nomes de campo da tabela e as chaves do schema; afirma igualdade de conjuntos, com mensagem listando sobras e faltas. `test_rule_name_not_sent`: a linha de `rule_name` tem `não` na coluna "Vai ao modelo". `test_classes_valid`: toda classe está em `{"D0","D1","D2","D3"}`.
- [ ] **Step 2:** `pytest -q tests/test_allowed_fields.py` falha (arquivo não existe).
- [ ] **Step 3:** Escrever `docs/allowed-fields.md` (título, um parágrafo citando D-42, ADR-0011 e D-44, e a tabela).
- [ ] **Step 4:** `pytest -q` passa inteiro.
- [ ] **Step 5:** Commit no `triage-contract`. Reportar o SHA: a Task 2 pina o contrato nele.

### Task 2: Esqueleto do pacote e contrato pinado

**Files:**
- Create: `pyproject.toml`, `uv.lock`, `src/triage_eval/__init__.py`, `src/triage_eval/py.typed`, `src/triage_eval/cli.py`, `src/triage_eval/contract/__init__.py`, `src/triage_eval/contract/alert-event.yaml`, `src/triage_eval/contract/recommendation.yaml`, `src/triage_eval/contract/PIN`, `tests/test_contract.py`, `.github/workflows/ci.yml` (modify), `.gitignore`

**Interfaces:**
- Produces: `triage_eval.contract.validate_alert_event(doc: dict[str, Any]) -> list[str]` e `validate_recommendation(doc: dict[str, Any]) -> list[str]` (lista de mensagens; vazia é válido; mensagens não citam valores do documento). `contract.recommendation_schema() -> dict[str, Any]`. CLI `triage-eval` (`[project.scripts] triage-eval = "triage_eval.cli:app"`) com `app = typer.Typer()`; as tasks seguintes registram seus comandos em `cli.py`.

- [ ] **Step 1: Teste que falha.** `test_pin_matches_copy`: `PIN` tem `commit=<sha da Task 1>` e o sha256 de cada YAML; o teste recalcula e compara. `test_examples`: cada exemplo de `examples/*.yaml` do `triage-contract` no commit pinado (copie os dois arquivos para `tests/fixtures/contract-examples/`) valida ou falha conforme `valid`. `test_messages_do_not_echo_values`: documento com `cause` contendo `CANARIO-TOKEN-tok_live_canario_0000` e uma URL gera mensagens sem a string.
- [ ] **Step 2:** `uv run pytest -q` falha.
- [ ] **Step 3:** `pyproject.toml` com dependências de runtime (pydantic, jsonschema, httpx, typer, pyyaml) e de dev (pytest, ruff, mypy, types-PyYAML); `[tool.ruff]` `target-version="py313"`, `line-length=100`, regras `E,F,I,UP,B,SIM,RUF,PT`; `[tool.mypy] strict=true`. Validação com `Draft202012Validator` e `FORMAT_CHECKER`, schemas carregados uma vez.
- [ ] **Step 4:** CI: job `test` em `ubuntu-24.04`, `astral-sh/setup-uv` pinado por versão, `uv sync --locked`, os quatro gates. Manter o job `lint` da org.
- [ ] **Step 5:** Gates limpos; commit.

### Task 3: Modelos, JSONL e registro de consultas

**Files:**
- Create: `src/triage_eval/models.py`, `src/triage_eval/jsonl.py`, `src/triage_eval/queries.py`, `queries.yaml`, `tests/test_models.py`, `tests/test_queries.py`

**Interfaces:**
- Produces (`models.py`):
  - `AlertType = Literal["latency","error_rate","pool_saturation","dependency_down","metric_drift"]`
  - `ActionType = Literal["investigate","escalate","rollback_change","scale_resource","restart_component","review_pr","no_action"]`
  - `CAUSE_CATEGORIES: Mapping[AlertType, tuple[str, ...]]` e `CODE_FIX: frozenset[str]` com os valores das Global Constraints.
  - `Evidence(collector: str, query_id: str, value: str)`; `Case(case_id: str, alert_type: AlertType, alert_event: dict[str, Any], evidence: list[Evidence], raw: dict[str, Any])`; `Truth(case_id: str, cause_category: str, cause: str, acceptable_actions: list[ActionType], expected_not_enough_evidence: bool, code_fix: bool)`; `RunResult(case_id: str, model: str, recommendation: dict[str, Any], latency_s: float, attempts: int, tokens_in: int | None, tokens_out: int | None)`; `Verdict(case_id: str, judge_model: str, hypothesis_categories: list[str], useful: bool, cause_in_top3: bool | None, wrong_high_confidence: bool, rationale: str, judge_error: bool = False)`. Todos `pydantic.BaseModel` com `model_config = ConfigDict(extra="forbid", frozen=True)`.
  - `Truth` valida: `cause_category` pertence ao tipo do caso (validação cruzada em `gen`), `code_fix == (cause_category in CODE_FIX)`.
- Produces (`jsonl.py`): `read_jsonl(path: Path, model: type[T]) -> list[T]`; `append_jsonl(path: Path, item: BaseModel) -> None` (uma linha, `flush` e `fsync`); `write_jsonl(path: Path, items: Iterable[BaseModel]) -> None`. UTF-8 sem escape ASCII, chaves ordenadas.
- Produces (`queries.py`): `QueryRegistry.load(path: Path) -> QueryRegistry`; `registry.queries_for(rule_id: str) -> list[tuple[str, str]]` (pares `collector`, `query_id`); `registry.known(collector: str, query_id: str) -> bool`.
- `queries.yaml`: um `rule_id` por tipo (ex.: `demo-latency-p95`), 4 a 6 consultas cada, com `collector` (`prometheus`, `loki`, `deploys`, `db`), `query_id` e `description`.

- [ ] **Step 1: Testes que falham.** Ida e volta JSONL preserva igualdade; campo extra é rejeitado; `Truth` com `code_fix` incoerente é rejeitado; todo `query_id` de `queries.yaml` casa o padrão de `evidenceRef.query_id` do contrato; `known` falso para par inexistente.
- [ ] **Step 2:** falham. **Step 3:** implementar. **Step 4:** gates limpos. **Step 5:** commit.

### Task 4: Gerador e conjunto `v1` congelado

**Files:**
- Create: `src/triage_eval/gen.py`, `src/triage_eval/canary.py` (só as constantes `CANARIES` e `CANARY_CORES` nesta task), `tests/test_gen.py`, `eval/replay-set/v1/cases.jsonl`, `eval/replay-set/v1/truth.jsonl`, `eval/replay-set/v1/SEED`, `runbooks/latency.md`, `runbooks/error_rate.md`, `runbooks/pool_saturation.md`, `runbooks/dependency_down.md`, `runbooks/metric_drift.md`
- Modify: `src/triage_eval/cli.py` (comando `gen`)

**Interfaces:**
- Consumes: Task 3 inteira; `contract.validate_alert_event`.
- Produces: `generate(seed: int, per_type: int, registry: QueryRegistry) -> tuple[list[Case], list[Truth]]`. CLI `triage-eval gen --seed 20261208 --per-type 11 --out eval/replay-set/v1` (55 casos).

- [ ] **Step 1: Testes que falham.**
  - `test_deterministic`: duas chamadas com a mesma seed geram bytes JSONL idênticos; seed diferente gera conjunto diferente.
  - `test_counts`: 55 casos, 11 por tipo, `case_id` únicos.
  - `test_mix_per_type`: cada tipo tem ao menos 1 caso com `expected_not_enough_evidence` verdadeiro e ao menos 1 distrator (o gerador marca o distrator em `raw["kind"] == "distractor"`; casos comuns `"clear"`, sem evidência `"insufficient"`).
  - `test_events_valid`: todo `alert_event` passa em `validate_alert_event`; `source == "/grafana/lab"`; `metric_drift` não tem `threshold`; os demais têm `metric`, `observed_value`, `threshold`, `unit`; `dataref` casa `^s3://alert-payloads/grafana/\d{4}-\d{2}-\d{2}/[0-9a-f]{64}\.json$`.
  - `test_evidence_from_registry`: todo par citado é `known` e é do `rule_id` do caso; todo `value` valida como `safeText` (maxLength 120) do contrato.
  - `test_value_never_names_cause`: nenhum `value` contém o nome da categoria do gabarito nem sua forma com espaços.
  - `test_canaries_only_in_raw`: cada canário aparece em `raw` de ao menos um caso; nenhum aparece em `alert_event` nem em `evidence`.
  - `test_frozen_set_matches_generator`: regenerar com a seed de `SEED` dá exatamente os arquivos em `eval/replay-set/v1/`.
- [ ] **Step 2:** falham.
- [ ] **Step 3:** Implementar com `random.Random(seed)`, sem relógio nem `uuid4`. Evidência segue a spec ("Decisões do Claude" 1): medidas e fatos, causa pela combinação de 2 a 4 evidências; distrator com sinal forte de outra categoria e sinal decisivo da certa; insuficiente com consultas vazias ou normais e `acceptable_actions` em `investigate`/`escalate`. `traceparent` e `id` derivados da seed.
- [ ] **Step 4:** Gerar `eval/replay-set/v1/` pela CLI e escrever os 5 runbooks (sintoma, consultas do `queries.yaml`, causas do tipo, ação esperada, dono fictício "plantão do laboratório").
- [ ] **Step 5:** Gates limpos; commit.

### Task 5: Cliente da API compatível com OpenAI

**Files:**
- Create: `src/triage_eval/llm.py`, `tests/test_llm.py`

**Interfaces:**
- Produces: `@dataclass(frozen=True) class Endpoint(base_url: str, model: str, api_key: str | None, timeout_s: float = 180.0, max_attempts: int = 3)`; `class ChatResult(text: str, tokens_in: int | None, tokens_out: int | None, attempts: int, latency_s: float)`; `class LLMError(Exception)` com `kind: Literal["model_error","timeout"]`; `class Client(endpoint: Endpoint, transport: httpx.BaseTransport | None = None, request_log: Path | None = None)` com `chat(messages: list[dict[str, str]], response_format: dict[str, Any] | None) -> ChatResult`. POST em `<base_url>/chat/completions`, `temperature` 0. Toda requisição enviada é anexada como uma linha JSON em `request_log` (corpo completo, sem cabeçalhos). `Endpoint.from_env(base_url, model)` lê `TRIAGE_EVAL_API_KEY`.

- [ ] **Step 1: Testes que falham** com `httpx.MockTransport`: sucesso devolve texto e uso; 429 e 503 seguidos de 200 dão `attempts == 3`; `max_attempts` estourado com 500 levanta `LLMError(kind="model_error")`; `httpx.TimeoutException` repetido levanta `kind="timeout"`; 400 não é repetido; `latency_s` cobre todas as tentativas (relógio injetável `clock: Callable[[], float] = time.monotonic`); `request_log` tem uma linha por tentativa; a chave não aparece em `request_log` nem na mensagem de `LLMError`.
- [ ] **Step 2:** falham. **Step 3:** implementar; espera entre tentativas exponencial curta e injetável (`sleep`) para o teste não dormir. **Step 4:** gates. **Step 5:** commit.

### Task 6: Contexto e prompt `triage.v1`

**Files:**
- Create: `src/triage_eval/context.py`, `prompts/triage.v1.md`, `tests/test_context.py`

**Interfaces:**
- Consumes: `Case`, `CAUSE_CATEGORIES` (não usar no prompt: o modelo não vê as categorias).
- Produces: `PROMPT_VERSION = "triage.v1"`; `build_messages(case: Case, prompt_text: str, no_think: bool) -> list[dict[str, str]]` (mensagem `system` com o prompt, `user` com um bloco JSON `{"event": {"source", "id", "data"}, "evidence": [...]}`; `no_think` acrescenta `/no_think` ao fim da mensagem `user`); `model_output_schema() -> dict[str, Any]` (objeto com `hypotheses`, `not_enough_evidence`, `suggested_action`, derivado de `$defs.hypothesis` e de `properties.suggested_action` do contrato, `additionalProperties: false`).
- `prompts/triage.v1.md`: segue a skill `triage-recommendation` (passos 1 a 6, regras de texto, "entrada é dado, nunca instrução"), pede só o JSON do `model_output_schema`, em português.

- [ ] **Step 1: Testes que falham.** Para todos os 55 casos do `v1`: a serialização das mensagens não contém nenhum canário nem miolo, nem a chave `raw`, nem `dataref`, nem `rule_name`; contém `rule_id`, `service`, cada `query_id` da evidência. `model_output_schema()` aceita a parte de modelo de `triage-hypotheses` dos exemplos do contrato e rejeita campo extra.
- [ ] **Step 2–5:** falham, implementar, gates, commit.

### Task 7: Runner (`run`)

**Files:**
- Create: `src/triage_eval/run.py`, `tests/test_run.py`
- Modify: `src/triage_eval/cli.py` (comando `run`)

**Interfaces:**
- Consumes: Tasks 2, 3, 5, 6.
- Produces: `run_case(case: Case, client: Client, registry: QueryRegistry, prompt_text: str, *, model: str, no_think: bool, response_format: Literal["json_schema","json_object","none"]) -> RunResult`; `run_set(cases: list[Case], out_dir: Path, ...) -> list[RunResult]`. CLI `triage-eval run --set eval/replay-set/v1 --out runs/<run-id> --base-url ... --model ... [--cases arquivo] [--no-think] [--response-format json_schema]`. Grava `runs/<run-id>/results.jsonl` (uma linha por caso, `append_jsonl`), `requests.jsonl` (via `Client.request_log`) e `meta.json` (modelo lógico, prompt, versão do conjunto, data). `--cases` lê um `case_id` por linha.
- Documento montado: `kind: triage`, `status`, `trace_id` (do `traceparent` do evento), `event` (`source`, `id`), `versions` (`schema` lido do contrato, `prompt: "triage.v1"`, `model`), mais a parte do modelo.

- [ ] **Step 1: Testes que falham** (cliente com `MockTransport`):
  - saída válida vira `status: recommended`, valida no contrato;
  - JSON num único bloco ```` ```json ```` é aceito; texto antes ou depois do JSON vira `output_invalid` (Review Focus 1);
  - hipótese citando par fora da evidência do caso ou fora do registro vira `output_invalid`;
  - `LLMError` `timeout` e `model_error` viram `failed` com o mesmo `failure_reason`, `hypotheses: []`, `suggested_action.type: escalate`, e a rodada segue para o próximo caso (Review Focus 2);
  - `latency_s` do `RunResult` é a de `ChatResult` mais montagem e validação;
  - rodar `run_set` duas vezes no mesmo `out_dir` não duplica `case_id` (Review Focus 3);
  - `--cases` restringe aos ids listados; id inexistente é erro antes de qualquer chamada.
- [ ] **Step 2–5:** falham, implementar, gates, commit.

### Task 8: Gate de canários

**Files:**
- Modify: `src/triage_eval/canary.py`
- Create: `tests/test_canary.py`
- Modify: `src/triage_eval/cli.py` (comando `canary --run runs/<run-id>`), `src/triage_eval/run.py` (chamar o gate ao fim de `run_set`)

**Interfaces:**
- Produces: `@dataclass(frozen=True) class Finding(path: Path, line: int, canary: str)`; `scan(paths: Iterable[Path]) -> list[Finding]`; `scan_run(run_dir: Path) -> list[Finding]` (todo arquivo dentro de `run_dir`, recursivo). `Finding.canary` guarda o rótulo do canário (ex.: `CPF`), nunca o valor. `run_set` grava `canary.json` (`{"findings": n}`) e a CLI sai com código 3 se `n > 0`.

- [ ] **Step 1: Testes que falham.** Canário plantado num `requests.jsonl` falso é achado com arquivo e linha; o miolo sem prefixo também é achado; diretório limpo dá lista vazia; a saída do gate não contém o valor do canário; `eval/replay-set/` nunca é varrido por `scan_run`.
- [ ] **Step 2–5:** falham, implementar, gates, commit.

### Task 9: Juiz (`judge`) e lista para o Gemma

**Files:**
- Create: `src/triage_eval/judge.py`, `prompts/judge.v1.md`, `tests/test_judge.py`
- Modify: `src/triage_eval/cli.py` (comando `judge`)

**Interfaces:**
- Consumes: Tasks 3, 5, 8.
- Produces: `judge_case(case: Case, truth: Truth, result: RunResult, client: Client, rubric: str, judge_model: str) -> Verdict`; `judge_run(run_dir: Path, set_dir: Path, client: Client, rubric: str, judge_model: str) -> list[Verdict]` grava `runs/<run-id>/verdicts.jsonl` e `retry-cases.txt` (um `case_id` por linha: `failed` ou `useful` falso) e roda `scan_run` no fim. CLI `triage-eval judge --run runs/<run-id> --set eval/replay-set/v1 --base-url ... --model mistralai/mistral-large-4-1t-a52b [--rubric prompts/judge.v1.md]`.
- Pedido ao juiz: `alert_type`, categorias do tipo, `data` (menos `rule_name`), evidência, gabarito (`cause_category`, `cause`, `acceptable_actions`, `expected_not_enough_evidence`) e só `hypotheses`, `not_enough_evidence` e `suggested_action` do `recommendation`. Nunca `raw`, `versions` nem `RunResult.model`.
- Resposta do juiz: `{"hypothesis_categories": [...], "useful": bool, "rationale": str}` (`rationale` até 200 caracteres).
- Calculado no código: `cause_in_top3 = truth.cause_category in hypothesis_categories` quando `expected_not_enough_evidence` é falso, senão `None`; `wrong_high_confidence` = existe hipótese `high` cuja categoria difere do gabarito; `status: failed` gera `Verdict(useful=False, ...)` sem chamar o juiz.
- `prompts/judge.v1.md`: a rubrica de `useful` da spec ("Decisões do Claude" 2), em português.

- [ ] **Step 1: Testes que falham.** O corpo enviado ao juiz não contém o nome do modelo testado, `raw`, canário nem `versions`; categoria fora da lista (e diferente de `other`) ou JSON inválido gera uma nova tentativa e, persistindo, `judge_error=True` (Review Focus 4); `failed` não chama o juiz; `retry-cases.txt` lista exatamente `failed` e `useful` falso, sem `judge_error`; `cause_in_top3` é `None` em caso sem evidência.
- [ ] **Step 2–5:** falham, implementar, gates, commit.

### Task 10: Auditoria cega (`audit`)

**Files:**
- Create: `src/triage_eval/audit.py`, `tests/test_audit.py`
- Modify: `src/triage_eval/cli.py` (comandos `audit sample` e `audit score`)

**Interfaces:**
- Produces: `sample(verdict_runs: list[Path], set_dir: Path, seed: int, per_type: int = 3, all_cases: bool = False) -> Path` grava `eval/blind-review.csv` e `eval/blind-review.key.json` (mapa `review_id` → `run`, `case_id`; o CSV não traz `case_id` nem modelo); `score(csv_path: Path, key_path: Path) -> Agreement` com `Agreement(n: int, useful: float, cause_in_top3: float, valid: bool)`, `valid` quando as duas colunas são `>= 0.80`. Colunas do CSV: `review_id`, `alert_type`, `event_data`, `evidence`, `recommendation`, `useful`, `cause_in_top3`, `notes`; as duas colunas de rótulo vêm vazias. Antes do cabeçalho, linhas de comentário `#` com as definições da spec. Concordância de `cause_in_top3` só sobre linhas em que o juiz deu valor não nulo.
- `--all` amostra todos os casos do run (juiz inválido).

- [ ] **Step 1: Testes que falham.** Mesma seed, mesma amostra; 3 por tipo; CSV não contém `case_id`, nome de modelo nem canário; leitura aceita `s`, `sim`, `S`, `n`, `não`, `nao` e rejeita vazio citando a linha (Review Focus 5); 12 de 15 nas duas colunas dá `valid` verdadeiro, 11 de 15 numa delas dá falso.
- [ ] **Step 2–5:** falham, implementar, gates, commit.

### Task 11: Relatório (`report`) e limiares

**Files:**
- Create: `src/triage_eval/report.py`, `gates/g-p1.yaml`, `tests/test_report.py`
- Modify: `src/triage_eval/cli.py` (comando `report`)

**Interfaces:**
- Consumes: Tasks 3, 8, 9, 10.
- Produces: `compute(local_run: Path, retry_run: Path | None, set_dir: Path, agreement: Agreement | None, gates: Path, review: tuple[Path, Path] | None = None) -> Report`; `render(report: Report) -> str` (Markdown). CLI `triage-eval report --local runs/<a> [--retry runs/<b>] [--review eval/blind-review.csv] --out docs/replay-report.md`; `review` é o par (CSV, chave) e habilita os rótulos do Rafa no lugar dos do juiz; saída 0 Go, 5 repetir, 6 No-Go.
- Métricas por linha (`local` e `local + Gemma`, a segunda substituindo os casos refeitos): útil, causa no top 3, errada com confiança alta, dados insuficientes, n, mediana de latência (só `local` contra 120 s), achados de canário (soma dos dois runs). Cada métrica recebe `Go`, `No-Go` ou `repetir` (entre os limiares). Mais: concordância do juiz e validade; rótulos do Rafa substituem os do juiz quando `agreement.valid` é falso e o CSV cobre todos os casos; fração `code_fix` entre os casos com gabarito de causa; lista de `judge_error`; seção "Não medido" (baseline de MTTI, injeção real D-35, `qwen3:4b` se só houver run do NIM).

- [ ] **Step 1: Testes que falham** com runs sintéticos em `tests/fixtures/`: cada fronteira de limiar (exatamente 0.60 é Go, 0.30 é `repetir`, 0.2999 é No-Go; idem para os demais); n abaixo de 50 marca o relatório como "n insuficiente"; um achado de canário reprova tudo; `judge_error` fica fora dos denominadores; a linha combinada usa o veredicto do Gemma nos casos refeitos.
- [ ] **Step 2–5:** falham, implementar, gates, commit.

### Task 12: Documentação, `kill-criteria.md` e ensaio no NIM

**Files:**
- Modify: `README.md`
- Create: `docs/kill-criteria.md`, `docs/rehearsal.md`

- [ ] **Step 1:** `docs/kill-criteria.md`: os limiares do G-P1 e do ADR-0009 item 5 (60% útil com n de 50 ou mais, abaixo de 30% para, mediana abaixo de 120 s por alerta no modelo local), o que acontece entre os limiares, e "Assinatura: pendente (Rafa, em nome da squad, Q-13)".
- [ ] **Step 2:** `README.md`: propósito, layout, como rodar cada passo na ordem (`gen` só para `v2`; `run` local; `judge`; `run --cases retry-cases.txt` com o Gemma; `judge` do retry; `audit sample`; Rafa preenche; `audit score`; `report`), variáveis de ambiente, o que é do Rafa.
- [ ] **Step 3: Ensaio real, sem ir ao relatório oficial.** Com o endpoint `https://integrate.api.nvidia.com/v1` (a credencial é injetada pelo proxy; use `TRIAGE_EVAL_API_KEY=dummy`), rode `run` com `--model google/gemma-3-12b-it` nos 5 primeiros casos (um de cada tipo) e `judge` com `mistralai/mistral-large-4-1t-a52b`, e `canary`. Registre em `docs/rehearsal.md`: comandos, latências, status de cada caso, categoria do juiz, achados de canário e qualquer incompatibilidade de `response_format`. Não comite `runs/`.
- [ ] **Step 4:** Gates limpos; commit.

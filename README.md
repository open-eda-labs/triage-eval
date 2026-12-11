# triage-eval

Runner de replay, gabarito de desfecho em JSONL, canários D2/D3, suíte de injeção em português e casos de tool-calling. Só dados sintéticos ou públicos.

## Estado

P1 (replay offline da triagem) está implementada: gerador do conjunto, runner, juiz, auditoria cega, gate de canários e relatório do G-P1. O conjunto `v1` (55 casos, 5 tipos) está congelado em `eval/replay-set/v1/`. Faltam o que é do Rafa (ver abaixo) e o relatório oficial: `docs/rehearsal.md` registra só um ensaio com poucos casos, não o resultado do G-P1. Decisões relacionadas: D-34, D-38, D-44, ADR-0008, ADR-0009 e ADR-0011. Desenho em `docs/superpowers/specs/2026-12-07-triage-eval-replay-design.md`; limiares em `docs/kill-criteria.md`.

## Layout

- `src/triage_eval/`: pacote e CLI `triage-eval`.
- `eval/replay-set/v1/`: `cases.jsonl`, `truth.jsonl` e `SEED`. Os canários D2/D3 vivem só em `raw`.
- `prompts/`: `triage.v1.md` (triagem) e `judge.v1.md` (rubrica do juiz).
- `queries.yaml` e `prompts/triage.v1.md`: links para os arquivos empacotados em `src/triage_eval/` (o pacote instalado por commit não vê a raiz). `queries.yaml` guarda as consultas fixas por regra. `runbooks/`: um por tipo. `gates/g-p1.yaml`: limiares.
- `runs/<id>/`: rodadas (no `.gitignore`). `eval/blind-review.csv` e `.key.json`: auditoria cega de 15 casos; `eval/blind-review-all.csv` e `.key.json`: a variante `--all`.

## Como rodar

Python 3.13 e `uv`. Rode `uv sync --locked` e use `uv run triage-eval <comando> --help` para as opções de cada passo.

1. `gen --out eval/replay-set/v2`: só para um conjunto novo. O `v1` está congelado; mudar o gerador exige `v2`.
2. `run --set eval/replay-set/v1 --out runs/local --base-url <url> --model qwen3:4b --no-think`: modelo local (Ollama, `http://localhost:11434/v1`). `--no-think` põe `/no_think` no fim da mensagem e manda `"reasoning_effort": "none"`: o Ollama 0.40.13 ignora o `/no_think` sozinho, e o `qwen3` pensa até o timeout (2026-12-11, notebook do Rafa). Endpoint que recuse o campo responde HTTP 400 (`model_error`); nele, rode sem `--no-think`. Sai com 3 se achar canário. `run` e `judge` aceitam `--timeout` (segundos por requisição, padrão 180) e `--max-attempts` (tentativas por requisição, padrão 3); os dois ficam em `meta.json` e `judge-meta.json`, e a retomada que muda algum deles entra na lista `resumes` do mesmo arquivo. O juiz não tem retentativa própria: o total de tentativas por caso é `--max-attempts`. Juiz lento (modelo de raciocínio): aumente `--timeout`.
3. `judge --run runs/local --set eval/replay-set/v1 --base-url <url> --model mistralai/mistral-large-4-1t-a52b`: grava `verdicts.jsonl` e `retry-cases.txt` (casos não úteis, incluindo `failed`, e que o juiz conseguiu julgar). Casos com `judge_error` (juiz indisponível ou timeout) não vão para o Gemma: rode `judge` de novo (ele retoma) até não restar nenhum antes do retry e do relatório. Reserva do juiz: `moonshotai/kimi-k3.1-pro`.
4. `run --cases runs/local/retry-cases.txt --out runs/retry ...` com o Gemma no NIM, depois `judge` nessa rodada. O Gemma 4 31B não aparece na listagem do NIM de 2026-12-08: o Rafa escolhe o substituto.
5. `audit sample --run runs/local --run runs/retry --set eval/replay-set/v1`: sorteia 15 casos (3 por tipo) e grava `eval/blind-review.csv` e a chave. Com `--all`, grava todos os casos julgados em `eval/blind-review-all.csv` e `eval/blind-review-all.key.json`, sem tocar na auditoria de 15 casos; use quando o juiz for inválido.
6. O Rafa preenche o CSV (ver "É do Rafa"). O CSV não revela a configuração, mas traz o gabarito (coluna `truth`). Re-salvar na planilha (BOM, `;`, linhas `#` entre aspas) é aceito.
7. `audit score`: concordância por coluna; sai com 0 se válida, 4 se abaixo de `judge_agreement_min` de `gates/g-p1.yaml` (80%; `--gates` troca o arquivo). O CSV `--all` é recusado (exit 2): só a auditoria de 15 casos valida o juiz.
8. `report --local runs/local --retry runs/retry --set eval/replay-set/v1 --review eval/blind-review.csv --out docs/replay-report.md`: `--review` (15 casos) decide a validade do juiz, e só vale se a chave e as linhas auditadas cobrirem exatamente as rodadas do relatório e o juiz e a rubrica forem os mesmos em `local` e `retry`; senão o veredicto é no máximo "repetir". `--labels eval/blind-review-all.csv` (opcional, chave em `--labels-key`) só entra com o juiz inválido: os rótulos do Rafa substituem os do juiz e nunca validam o juiz. O relatório recusa `retry` com casos fora de `runs/local/retry-cases.txt`, rodada de outro conjunto que `--set` e juiz igual ao modelo testado. sai com 0 (Go), 5 (repetir) ou 6 (No-Go). O veredicto vem da linha de decisão ("local + Gemma" com retry, senão "local"); como o Gemma só refaz o que o juiz escolheu, a linha combinada é um limite superior. A mediana de latência local e a soma dos canários valem para o veredicto inteiro.

`canary --run runs/<id>` roda o gate sozinho (sai com 3 se achar). Entrada inválida (`ValueError`) sai com 2 em `run`, `canary`, `judge`, `audit` e `report`.

## Uso como biblioteca

O `alert-triage` instala por commit: `pip install git+https://github.com/open-eda-labs/triage-eval@<sha>` (ADR-0013). O registro de consultas e o prompt vão dentro do pacote.

```python
from triage_eval import Client, Endpoint, Evidence, QueryRegistry, load_default_prompt, triage

registry = QueryRegistry.load_default()  # triage_eval/queries.yaml
prompt = load_default_prompt()  # triage_eval/prompts/triage.v1.md (PROMPT_VERSION)
with Client(Endpoint.from_env(base_url, model)) as client:
    res = triage(
        alert_event,
        evidence,
        client,
        registry,
        prompt,
        model="m",
        no_think=True,
        response_format="json_object",
    )
res.recommendation  # dict validado contra o contrato; falha vira status "failed"
```

`res.case_id` é `alert_event["id"]`. É o mesmo código que o `run` do replay executa (`run_case` chama `triage`).

## Variáveis de ambiente

- `TRIAGE_EVAL_API_KEY`: chave do endpoint, opcional (o Ollama local não pede). Nunca entra em artefato ou log.

## O que o NIM aceita

O ensaio de 2026-12-08 achou três limites; os dois primeiros já têm correção (detalhes em `docs/rehearsal.md`):

- `--response-format json_schema` dava HTTP 400 no NIM porque o schema do contrato usa look-around em `pattern`. Agora o `response_format` leva `generation_schema()`, o mesmo schema sem nenhum `pattern`; as regex do contrato valem na validação da resposta. Conferido no NIM (llguidance), no xgrammar (vLLM) e no llama-server `b12973`, o do Ollama v0.40.21 (ver `docs/rehearsal.md`).
- `--model` é o nome lógico gravado em `versions.model`, que não aceita `/`. Para ids do NIM use `--api-model`: `--model gemma-3-12b --api-model google/gemma-3-12b-it`.
- `google/gemma-3-12b-it` consta na listagem, mas responde HTTP 404 para a conta do laboratório.

## É do Rafa

- Criar os repositórios e a credencial do NIM.
- Rodar o `qwen3:4b` no notebook (Ollama) e escolher o substituto do Gemma 4 31B.
- Preencher `eval/blind-review.csv` (e, se pedido, `eval/blind-review-all.csv`) sem tentar descobrir a configuração e sem abrir os `blind-review*.key.json` enquanto rotula: eles nomeiam as rodadas. Colunas `useful` e `cause_in_top3` com `s` ou `n`; as definições estão no cabeçalho do CSV.
- Decidir o ponto aberto de `docs/kill-criteria.md` e assinar (Q-13).

## Contexto

Este repositório faz parte do laboratório open-eda-labs: workflows agênticos disparados por eventos, com Argo Workflows e padrões abertos. Cada peça trocável é um repositório que só depende do contrato versionado em `triage-contract` (D-01, D-27).

A fonte da verdade é o [Plano Mestre](https://github.com/open-eda-labs/open-eda-labs.github.io/blob/main/docs/PLANO_MESTRE.md).

As regras do laboratório valem para todos os repositórios e estão no [perfil da organização](https://github.com/open-eda-labs).

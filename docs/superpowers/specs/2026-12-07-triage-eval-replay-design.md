# Design: replay offline de P1 no `triage-eval`

Data: 2026-12-07. Estado: rascunho para aprovação do Rafa; perguntas do revisor respondidas em 2026-12-08.

## Intenção

P1 responde "a triagem é útil?" e decide se o programa continua (Plano Mestre, P1 e G-P1). Pelo corte do ADR-0009 (item 9), G-P1 é obrigatório e roda sem cluster. Este design constrói o que mede isso: um conjunto de alertas sintéticos com gabarito, um runner que faz uma chamada estruturada por alerta, um juiz de outro modelo com auditoria cega do Rafa e um relatório contra os limiares do G-P1.

## Objetivos

1. Conjunto de replay versionado: 5 tipos de alerta do `demo-service` (latência alta, taxa de erro 5xx, saturação de pool, dependência fora do ar, desvio de métrica sem causa), 10 a 20 casos por tipo, 50 ou mais no total (ADR-0009, item 6), gerado por script com seed fixa.
2. Gabarito de desfecho em JSONL por caso (D-34) e um runbook por tipo.
3. Runner que monta o contexto só com campos permitidos, chama um endpoint compatível com a API do OpenAI e grava um `recommendation` válido no contrato (ou `failed`/`output_invalid`).
4. Juiz com rubrica fixa, modelo diferente do testado, e auditoria cega de 15 de 50 casos pelo Rafa; concordância abaixo de 80% invalida o juiz e o Rafa julga todos (ADR-0008).
5. Gate de canários (D-44): 0 canário D2/D3 nos pedidos ao modelo, nas saídas e nos artefatos gravados.
6. `docs/replay-report.md` com as métricas do G-P1 contra os limiares e a fração de casos com saída em código (Q-09).
7. `docs/allowed-fields.md` no `triage-contract`, derivado de `data` em `schemas/alert-event.yaml`, com teste que falha se `data` ganhar campo fora da lista (ADR-0009, item 10).
8. Rascunho de `docs/kill-criteria.md` para o Rafa assinar (ADR-0009, item 5).

## Não objetivos

- Tool-calling ou investigador com ferramentas (P4 não é feita, ADR-0009).
- Injeção real de falha no `demo-service`, Grafana ou InfluxDB (exige cluster; D-35 fica para quando houver cluster).
- Baseline de MTTI (`baseline-mtti.md`): sem plantão no laboratório, fica registrado como não medido no relatório.
- MLflow obrigatório: é opcional e só recebe métricas e parâmetros.
- Ollama nesta VM: o `qwen3:4b` roda no notebook do Rafa; aqui só se ensaia contra o NIM.

## Anti-objetivos

- Um número de utilidade que dependa de um juiz não auditado.
- Qualquer canário, payload bruto, anotação ou label livre num pedido ao modelo.
- Casos fáceis demais: o conjunto inclui casos sem evidência suficiente e casos com evidência que aponta para outra causa (distratores), para as métricas de "dados insuficientes" e "hipótese errada com confiança alta" terem o que medir.

## Restrições

- Python 3.13, `uv` com `pyproject.toml` e `uv.lock`; `ruff` (lint e formatação), `mypy --strict`, `pytest`; `pydantic` v2; `jsonschema` para validar contra o contrato; `httpx` para a API compatível com OpenAI (Ollama, NIM e LiteLLM falam a mesma); `typer` para a CLI. Versões pinadas no lock (D-40).
- Contrato: cópia pinada de `schemas/alert-event.yaml` e `schemas/recommendation.yaml` do `triage-contract` num commit fixo, com teste de deriva por hash (o mesmo padrão do `intake-adapter`).
- Só dados sintéticos (D-24). Classes de dado (D-42): casos D0; canários D2/D3 sintéticos e marcados.
- YAML para configuração, consultas fixas, rubrica e fixtures; JSONL para casos, gabarito e resultados (ADR-0001, D-34).
- Convenção antes de configuração: nada de arquivo de config por repositório além do `pyproject.toml`; parâmetros do endpoint por variável de ambiente e flags.
- Segredo (chave do NIM) só por variável de ambiente; nunca em artefato.

## Abordagens consideradas

- **A. Pacote próprio `triage_eval` com CLI (escolhida pelo Rafa).** Subcomandos `gen`, `run`, `judge`, `audit`, `report`. As regras que valem a medição (cegueira, canários, limiares) ficam explícitas e testadas, com poucas dependências. Custo: escrever o laço de avaliação.
- **B. `inspect-ai`.** Dá dataset, solver e scorer prontos, mas é dependência grande com formato próprio; cegueira, canários e relatório seriam nossos de qualquer forma.
- **C. Scripts soltos (`run_replay.py`).** Mais rápido, pior de testar e manter.

## Decidido pelo Rafa

- Python, com frameworks e qualidade de código modernos (2026-12-07).
- Abordagem A (2026-12-07).
- Do ADR-0008 e ADR-0009: modelo testado `qwen3:4b` local primeiro; Gemma 4 31B no NIM só nos casos em que o local falhar, com dado D0; juiz de modelo diferente com rubrica fixa e auditoria cega de 15 casos; limiares de `kill-criteria` (60% útil, 30% para, mediana abaixo de 120 s por alerta no local); 5 tipos, 10 a 20 casos cada.

## O design

### Layout do repositório

```
pyproject.toml, uv.lock
src/triage_eval/
  contract/            cópia pinada dos schemas + validação
  models.py            Case, Evidence, Truth, RunResult, Verdict (pydantic)
  gen.py               gerador com seed
  context.py           monta o prompt só com campos permitidos
  llm.py               cliente httpx da API compatível com OpenAI, com captura dos pedidos
  run.py, judge.py, audit.py, report.py, canary.py
  cli.py               typer: gen | run | judge | audit | report
queries.yaml           registro de consultas fixas por rule_id (collector, query_id, descrição)
prompts/triage.v1.md   prompt da triagem
prompts/judge.v1.md    rubrica fixa do juiz
eval/replay-set/v1/cases.jsonl, truth.jsonl   gerados e congelados no Git
runbooks/<tipo>.md
runs/<run-id>/         resultados de cada rodada (gitignored, exceto os que entram no relatório)
eval/blind-review.csv
docs/replay-report.md, docs/kill-criteria.md
```

### Caso e gabarito

- `cases.jsonl`, um caso por linha: `case_id`, `alert_type`, `alert_event` (válido no contrato, `source` `/grafana/lab`), `evidence` (lista de `collector`, `query_id`, `value` em texto curto já no formato `safeText`) e `raw` (o que ficaria atrás do `dataref`: anotações, labels livres, linhas de log; é onde moram os canários).
- `truth.jsonl`: `case_id`, `cause_category` (enum por tipo), `cause` (texto), `acceptable_actions` (subconjunto do enum `suggested_action.type`), `expected_not_enough_evidence` (bool), `code_fix` (bool, para Q-09).
- Composição por tipo: maioria com causa clara na evidência, alguns distratores e alguns sem evidência suficiente. Proporção exata fica para o construtor, desde que cada tipo tenha pelo menos um de cada.
- O gerador é determinístico: mesma seed, mesmos bytes. O conjunto `v1` é gerado uma vez e congelado; mudar o gerador exige `v2`.

### Consultas fixas

`queries.yaml` mapeia cada `rule_id` para as consultas que a coleta rodaria (D-06). A evidência de um caso só cita pares `collector`/`query_id` desse registro, e o runner rejeita uma hipótese que cite um par fora dele (vira `output_invalid`, como no passo 4 do Workflow).

### Runner (`run`)

- Entrada: conjunto, prompt versionado, endpoint (`--base-url`, `--model` como nome lógico, chave por variável de ambiente), `--cases` opcional para rodar um subconjunto (é assim que o Gemma roda só nos casos que o local falhou).
- O contexto usa só `data`, `source` e `id` do evento e a lista de evidência (skill `triage-recommendation`). `raw` nunca entra.
- O modelo produz só `hypotheses`, `not_enough_evidence` e `suggested_action`; o runner preenche `kind`, `status`, `trace_id`, `event` e `versions` e valida o documento inteiro no contrato. Inválido vira `status: failed`, `failure_reason: output_invalid`, sem remendar texto.
- Grava por caso: o `recommendation`, latência, tokens de entrada e saída, e o modelo lógico. Pedido de saída em JSON pelo campo `response_format` quando o endpoint aceitar; sem ele, o texto é lido como JSON e validado igual.
- Timeout por chamada e número de tentativas em erro de transporte são parâmetros com padrão; erro de modelo vira `model_error`, timeout vira `timeout`.

### Juiz (`judge`)

- Modelo diferente do testado (proposta: `mistralai/mistral-large-4-1t-a52b` no NIM, que aparece na listagem de 2026-12-06; o Gemma 4 31B não aparece nela hoje). Rubrica fixa em `prompts/judge.v1.md`.
- Recebe `data` do evento, evidência, gabarito e o `recommendation`, sem o nome do modelo nem a configuração que o gerou.
- Devolve por caso: `useful`, `cause_in_top3`, `wrong_high_confidence` e uma justificativa curta. `not_enough_evidence` sai do próprio `recommendation`, sem juiz.

### Auditoria cega (`audit`)

- `audit sample` sorteia 15 casos com seed, embaralha, tira toda identificação de configuração e grava `eval/blind-review.csv` com colunas para o Rafa (`useful`, `cause_in_top3`, observação).
- `audit score` lê o CSV preenchido e calcula a concordância com o juiz nas duas colunas. Abaixo de 80%, o relatório marca o juiz como inválido e `audit sample --all` gera o CSV dos 50 para o Rafa.

### Relatório (`report`)

Tabela do G-P1 (n de 50 ou mais): útil (60% Go, menos de 30% No-Go), causa entre as 3 hipóteses (50% / 25%), hipótese errada com confiança alta (até 5% / mais de 15%), "dados insuficientes" (até 30% / mais de 60%), dado sensível (0 / qualquer). Mais: mediana de latência contra os 120 s, números do local e do Gemma separados (ADR-0009, item 4), concordância do juiz, fração de `code_fix` (Q-09) e o que não foi medido. Os limiares ficam num YAML lido pelo relatório, com os valores do plano.

### Gate de canários (`canary`)

- O gerador põe canários sintéticos marcados (CPF falso, PAN de teste, token falso; D-44) só em `raw`.
- O cliente `llm.py` guarda o corpo de todo pedido enviado na rodada. Ao fim de `run` e `judge`, o gate procura cada canário nesses corpos, nos resultados e em todo arquivo gravado em `runs/<run-id>/`. Um achado reprova a rodada e o relatório.
- Um teste prova que o gate pega um canário plantado de propósito num pedido.

### `allowed-fields.md` no `triage-contract`

Tabela com cada campo de `data` do `alert-event`, classe (D0 ou D1) e se vai ao modelo. Um teste lê `schemas/alert-event.yaml` e falha se `data` tiver campo fora da tabela ou se a tabela citar campo que não existe.

### CI

GitHub Actions só para CI: `uv sync --locked`, `ruff check`, `ruff format --check`, `mypy --strict`, `pytest`. Nenhuma chamada a modelo no CI: os testes usam um transporte falso do `httpx`.

## Decidido pelo Rafa em 2026-12-08

1. **Classe de `service` e `environment`.** Nome de serviço e de ambiente é identificador de código, não dado sensível: D0, pode ir a qualquer modelo sancionado, inclusive o NIM. O que exige anonimização antes do modelo é dado pessoal ou de cliente (CPF, CNPJ, telefone, nome de cliente e afins, D2). Registrado no ADR-0011. O `allowed-fields.md` traz `service` e `environment` como D0.
2. **Quando o Gemma roda.** Nos casos em que a saída do `qwen3:4b` foi `failed` ou o juiz a julgou não útil. Os números do local saem intactos no relatório; a combinação local + Gemma aparece em linha separada. Por isso `judge` roda antes de `run --cases` com o Gemma, e `run` aceita a lista de casos gerada a partir dos veredictos.
3. **`rule_name` fora do prompt.** O contexto do modelo não leva `rule_name`; o `rule_id` identifica a regra. O `allowed-fields.md` marca `rule_name` como "não vai ao modelo" (texto do emissor, superfície de injeção; fecha a decisão aberta do D-44).

## Decisões do Claude (revisáveis pelo Rafa)

Respostas às perguntas do revisor do design. Cada uma é chamada minha, não do Rafa.

1. **Dificuldade da evidência.** O `value` de uma evidência é medida ou fato observado (número com unidade, código de erro, contagem, evento de deploy com horário), nunca o nome da causa. A causa sai da combinação de 2 a 4 evidências. Distrator: uma evidência forte aponta para outra causa e outra, mais fraca mas decisiva, aponta para a certa. Sem evidência suficiente: as consultas voltam vazias ou normais. Alvo: dificuldade moderada, em que um modelo que só repete o alerta não passa.
2. **Métricas.**
   - O juiz classifica cada hipótese numa `cause_category` da lista do tipo (ou `other`). O código, não o juiz, calcula o resto a partir disso.
   - `cause_in_top3`: a categoria do gabarito está entre as categorias das hipóteses. O denominador são os casos com `expected_not_enough_evidence` falso.
   - `wrong_high_confidence`: o caso tem ao menos uma hipótese `high` de categoria diferente do gabarito. O denominador são todos os casos.
   - "dados insuficientes": fração de saídas com `not_enough_evidence` verdadeiro, sobre todos os casos.
   - `useful` é rótulo do juiz com rubrica ancorada em regra: útil quando a causa certa está entre as hipóteses e a ação está em `acceptable_actions`. Também é útil quando o caso não tem evidência e a saída diz `not_enough_evidence`. Saída `failed` nunca é útil.
   - Rafa recebe as mesmas definições no cabeçalho do CSV, para as colunas significarem o mesmo.
3. **Concordância.** Acerto bruto por coluna (`useful` e `cause_in_top3`). As duas precisam de 80% ou mais, ou seja, 12 de 15. Amostra estratificada: 3 casos por tipo, sorteados com seed, sem excluir casos sem evidência. Juiz inválido: o relatório mostra os números do juiz marcados como inválidos, e os rótulos do Rafa nos 50 casos os substituem quando o CSV completo existir.
4. **Modelos.** Juiz: `mistralai/mistral-large-4-1t-a52b`; reserva `moonshotai/kimi-k3.1-pro`. Os dois são diferentes do `qwen3:4b` e do Gemma. O juiz é parâmetro da CLI, e o relatório grava qual rodou. O modelo testado também é parâmetro. Se o Gemma 4 31B não existir no NIM na hora, o Rafa escolhe o substituto.
5. **Latência.** É o tempo de relógio do passo `run` por alerta, com tentativas, do envio à validação. O pensamento do `qwen3` é desligado pelo prompt e pela opção do endpoint quando houver. A saída em JSON é pedida por `response_format` com schema quando o endpoint aceitar.
6. **Canários.** O juiz também nunca recebe `raw`. O gate varre os pedidos ao modelo e ao juiz e tudo o que estiver em `runs/<run-id>/`. Só `eval/replay-set/` fica isento, porque guarda os canários por desenho.
7. **`triage-contract`.** A mudança é commit na branch de trabalho do `triage-contract`. O `triage-eval` pina a cópia dos schemas no commit em que a branch estiver ao fim desse passo, com hash no teste de deriva. Não importa pacote: o contrato não publica um.
8. **Campos opcionais.** "Desvio de métrica sem causa" omite `threshold`. Os demais tipos trazem `metric`, `observed_value`, `threshold` e `unit`. `ends_at` só em `resolved`, e o conjunto é todo `firing`. O `dataref` segue o formato do adapter: `s3://alert-payloads/grafana/<data>/<sha256>.json`. `id` e `traceparent` derivam da seed.

## Deixado ao construtor

- Nomes internos, divisão fina dos módulos, formato exato do prompt dentro do que a skill `triage-recommendation` pede.
- Proporção de distratores e de casos sem evidência por tipo (mínimo de um de cada por tipo).
- Valores padrão de timeout e de tentativas.
- Como os 5 tipos viram `rule_id`, `metric` e `unit` coerentes com o `demo-service`.

## O que o Rafa faz depois

1. Rodar `run` com o `qwen3:4b` no notebook (Ollama), depois `run --cases` com o Gemma nos casos que falharam.
2. Preencher `eval/blind-review.csv` sem saber a configuração.
3. Assinar `docs/kill-criteria.md`.

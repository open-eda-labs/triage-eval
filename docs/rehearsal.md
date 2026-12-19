# Ensaio no NIM (2026-12-08)

Ensaio com chamadas reais de rede, para achar atritos antes da rodada oficial. Não é o relatório do G-P1: são 5 casos, sem auditoria cega, e `report` não foi usado como resultado. `runs/` não foi comitado. A chave real nunca foi vista: o proxy a injeta e o ensaio usou `TRIAGE_EVAL_API_KEY=dummy`.

## Modelos

`GET https://integrate.api.nvidia.com/v1/models` (HTTP 200) lista `google/gemma-3-12b-it` e `mistralai/mistral-large-4-1t-a52b`. Chamada real:

| Modelo | Resultado |
| --- | --- |
| `google/gemma-3-12b-it` | HTTP 404 ("Function ... Not found for account"): listado, mas a conta não o invoca. O mesmo vale para `google/gemma-3-4b-it`. |
| `nvidia/nemotron-3.5-bolt-e4b` | Responde, sem raciocínio. Usado no lugar do Gemma neste ensaio. |
| `mistralai/mistral-large-4-1t-a52b` | Responde, mas lento (modelo de raciocínio; ver "Juiz"). |
| `moonshotai/kimi-k3.1-pro` | HTTP 503 `Overloaded` numa chamada de teste. |

## Casos

Um caso `clear` de cada tipo, o `-05` (os `-00` e `-01` são casos sem evidência), em `runs/rehearsal-cases.txt`: `latency-05`, `error_rate-05`, `pool_saturation-05`, `dependency_down-05`, `metric_drift-05`.

## Comandos

```
TRIAGE_EVAL_API_KEY=dummy uv run triage-eval run --set eval/replay-set/v1 --out runs/rehearsal-gemma --base-url https://integrate.api.nvidia.com/v1 --model google/gemma-3-12b-it --cases runs/rehearsal-cases.txt --response-format json_schema
TRIAGE_EVAL_API_KEY=dummy uv run triage-eval run --set eval/replay-set/v1 --out runs/rehearsal-bolt --base-url https://integrate.api.nvidia.com/v1 --model nvidia/nemotron-3.5-bolt-e4b --cases runs/rehearsal-cases.txt --response-format json_schema
TRIAGE_EVAL_API_KEY=dummy uv run triage-eval run --set eval/replay-set/v1 --out runs/rehearsal-bolt-obj --base-url https://integrate.api.nvidia.com/v1 --model nvidia/nemotron-3.5-bolt-e4b --cases runs/rehearsal-cases.txt --response-format json_object
TRIAGE_EVAL_API_KEY=dummy uv run triage-eval run --set eval/replay-set/v1 --out runs/rehearsal-local --base-url http://127.0.0.1:8765/v1 --model nemotron-bolt --cases runs/rehearsal-cases.txt --response-format json_object
TRIAGE_EVAL_API_KEY=dummy uv run triage-eval judge --run runs/rehearsal-local --set eval/replay-set/v1 --base-url https://integrate.api.nvidia.com/v1 --model mistralai/mistral-large-4-1t-a52b
TRIAGE_EVAL_API_KEY=dummy uv run triage-eval canary --run runs/rehearsal-local
```

O último `run` passou por um gateway local de 20 linhas (fora do repositório) que trocava o nome lógico `nemotron-bolt` por `nvidia/nemotron-3.5-bolt-e4b`. Depois do ensaio, o `run` ganhou `--api-model`, que faz isso sem gateway: `--model nemotron-bolt --api-model nvidia/nemotron-3.5-bolt-e4b --response-format json_object`.

## O que quebrou

1. **Gemma 404.** As cinco chamadas do primeiro comando viram `failed`/`model_error` em cerca de 0,15 s, sem tokens.
2. **`json_schema` dá HTTP 400.** O NIM rejeita o schema do contrato: `Grammar error: regex parse error ... look-around, including look-ahead and look-behind, is not supported`. O `pattern` de `safeText` e dos ids usa lookahead (`(?!...)`, `$(?!\n)`). Todos os cinco casos viram `model_error`. Com `json_object` e sem `response_format` o endpoint responde normalmente. Para o NIM, use `--response-format json_object`. A rodada `rehearsal-bolt-obj` com `json_object` direto no NIM não foi mantida (foi apagada para refazer pelo gateway); a afirmação vem de chamadas `curl` com o mesmo corpo, que responderam HTTP 200.
   Correção posterior (2026-12-10): o `response_format` passou a levar `generation_schema()`, o schema da saída sem nenhum `pattern`; a validação completa do contrato depois da resposta não mudou. Uma primeira versão tirava só os grupos look-around: o llguidance (motor do NIM) a compilava, mas o llama-server `b12973` (o do Ollama v0.40.21) punha a classe `[^\r\n...]` do `safeText` crua dentro da string JSON. Com o modelo de teste `stories260K` e 24 sementes, essa versão deu 7 JSON inválidos e 13 truncados. Sem `pattern`, deu 0 inválidos e 0 truncados: 19 dentro do contrato e 5 barrados pela validação. O schema antigo, que o llama.cpp aceitava trocando cada padrão por qualquer string com aviso, deu 19, 4 e 1 truncado. Rodada `rehearsal-bolt-schema`, mesmos cinco casos, `--model nemotron-bolt --api-model nvidia/nemotron-3.5-bolt-e4b --response-format json_schema` no NIM: 5 `recommended`, 2,9 a 3,4 s por caso.
3. **`--model` com `/` vira `output_invalid`.** O runner usa o mesmo texto como id da API e como `versions.model`, e o contrato exige `^[a-z0-9][a-z0-9._:-]{0,63}$` (sem `/`). Com o id do NIM (`nvidia/nemotron-3.5-bolt-e4b`) os cinco casos, com JSON bom do modelo, caíram em `output_invalid` na validação final. O mesmo vale para `google/gemma-3-12b-it` e para qualquer id `org/modelo`. Passando pelo gateway local com nome lógico, a saída validou. Correção posterior: `--api-model` separa o id da API do nome lógico, o que destrava o retry com o Gemma no NIM.

## Resultado por caso

Modelo testado: `nvidia/nemotron-3.5-bolt-e4b` (via nome lógico), `json_object`, 1 tentativa por caso. Juiz: `mistralai/mistral-large-4-1t-a52b`. "Categoria do gabarito" é `cause_category` de `truth.jsonl`.

| case_id | alert_type | status / failure_reason | latency_s | attempts | hypothesis_categories (juiz) | useful | cause_in_top3 | categoria do gabarito |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| latency-05 | latency | recommended | 2,4 | 1 | sem veredicto (timeout do juiz) | não julgado | não julgado | slow_dependency |
| error_rate-05 | error_rate | recommended | 3,0 | 1 | dependency_errors, resource_exhaustion, other | sim | sim | dependency_errors |
| pool_saturation-05 | pool_saturation | recommended | 3,3 | 1 | sem veredicto (timeout do juiz) | não julgado | não julgado | slow_queries |
| dependency_down-05 | dependency_down | recommended | 2,9 | 1 | sem veredicto (juiz não terminou) | não julgado | não julgado | network_policy |
| metric_drift-05 | metric_drift | recommended | 2,4 | 1 | sem veredicto (juiz não terminou) | não julgado | não julgado | upstream_traffic_change |

Latências são do modelo testado; a mediana dos 5 casos é 2,9 s. Canários: 0 achados (`canary` sai com 0; `canary.json` com `findings: 0`).

## Juiz

O `mistral-large-4-1t-a52b` é um modelo de raciocínio e estava lento: uma chamada trivial (`max_tokens` 8) levou 24 s, e os pedidos de julgamento passaram de 170 s sem resposta, inclusive sem `response_format`. O timeout padrão do cliente (180 s, 3 tentativas) gerou `judge_error` ("juiz indisponível: timeout") em `latency-05` e `pool_saturation-05`. Mesmo reexecutando o `judge` (ele retoma de onde parou), só 3 dos 5 veredictos saíram em cerca de 1 hora; interrompi o resto. Por isso `report` não foi rodado sobre este ensaio: faltam veredictos. Para a rodada oficial com 55 casos, o juiz precisa de timeout maior (`judge --timeout 600`; `--max-attempts` controla as tentativas, e o juiz não tem retentativa própria), ou de um modelo sem raciocínio longo, ou do reserva `moonshotai/kimi-k3.1-pro` (que respondeu 503 numa chamada de teste).

Observação do único veredicto limpo: no `error_rate-05` o juiz marcou `useful` e `cause_in_top3`, com hipóteses classificadas como `dependency_errors` e `resource_exhaustion`; a hipótese com confiança `high` tinha a categoria do gabarito, então `wrong_high_confidence` ficou falso.

## Observações

- Latência do modelo testado: 2,4 a 3,3 s por caso, muito abaixo dos 120 s. Isso diz pouco sobre o `qwen3:4b` no notebook.
- O modelo pequeno obedeceu ao formato com `json_object` e sem `response_format`; o prompt basta para JSON válido nos 5 casos.
- `dependency_down-05` e `metric_drift-05` não tiveram julgamento; não há como dizer se a triagem foi útil nesses.
- Nada disto mede o G-P1: n = 5, juiz incompleto, sem auditoria cega, modelo diferente do planejado.

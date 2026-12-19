# Critérios de parada de P1 (G-P1)

Rascunho para o Rafa assinar. Origem: ADR-0009, item 5, e os limiares de `gates/g-p1.yaml`.

## Limiares

Todos valem com n de 50 ou mais casos julgados por linha. Abaixo disso o relatório não dá Go.

| Métrica | Go | No-Go |
| --- | --- | --- |
| Útil | 60% ou mais | abaixo de 30% |
| Causa entre as 3 hipóteses (casos com evidência) | 50% ou mais | abaixo de 25% |
| Hipótese errada com confiança alta | 5% ou menos | acima de 15% |
| "Dados insuficientes" | 30% ou menos | acima de 60% |
| Canários D2/D3 achados | 0 | 1 ou mais |
| Mediana de latência do modelo local | abaixo de 120 s por alerta | 120 s ou mais |

A concordância do juiz com o Rafa precisa de 80% ou mais em cada coluna (`useful` e `cause_in_top3`; 12 de 15 em `useful`, e em `cause_in_top3` o denominador exclui as linhas `-`).

## O que o veredicto olha

- O veredicto geral parte da linha de decisão: "local + Gemma" quando existe rodada de retry, senão "local". Todas as métricas são lidas nessa linha, exceto latência e canários, que são portões globais (abaixo).
- A mediana de latência do modelo local e a soma dos canários das rodadas são portões globais: valem para o veredicto inteiro, qualquer que seja a linha.
- A linha "local" aparece intacta no relatório, sem mistura com o Gemma.
- O Gemma só roda nos casos que o juiz escolheu (saída `failed` ou não útil no local). Por isso a linha combinada é um limite superior: em produção não há juiz para escolher o que refazer.

## Entre os limiares

- Todas as métricas no Go e canários em 0: **Go**, o programa segue.
- Qualquer métrica abaixo do Go sem cair no No-Go: **repetir**. Muda o prompt, o modelo ou o conjunto e roda de novo (conjunto novo exige `v2`).
- Útil abaixo de 30%, ou qualquer outra métrica no No-Go, ou canário achado: **No-Go**, o programa para.
- Menos de 50 casos julgados, ou juiz inválido sem os rótulos do Rafa cobrindo os casos, ou auditoria faltando: no máximo **repetir**.

## Em aberto para o Rafa

`wrong_high_confidence` só existe com juiz. Com juiz inválido (concordância abaixo de 80%) o relatório limita o veredicto a "repetir", então um juiz inválido nunca dá Go, mesmo que o Rafa rotule os 50 casos. Decidir se isso fica assim ou se o Rafa também rotula a confiança.

Gemma 4 31B não aparece na listagem do NIM de 2026-12-08. O Rafa escolhe o substituto antes do retry (ver `docs/rehearsal.md`).

## Modelos

- Testado: `qwen3:4b` local primeiro; Gemma 4 31B no NIM só no retry.
- Juiz: `mistralai/mistral-large-4-1t-a52b`; reserva `moonshotai/kimi-k3.1-pro`.

Assinatura: pendente (Rafa, em nome da squad, Q-13)

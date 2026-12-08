"""Canários D2/D3 sintéticos: só em `raw` de `eval/replay-set/`, nunca no modelo."""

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

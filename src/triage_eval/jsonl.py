"""Leitura e escrita de JSONL tipado (UTF-8, chaves ordenadas)."""

import json
import os
from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel


def _line(item: BaseModel) -> str:
    return json.dumps(item.model_dump(mode="json"), ensure_ascii=False, sort_keys=True) + "\n"


def read_jsonl[T: BaseModel](path: Path, model: type[T]) -> list[T]:
    with path.open(encoding="utf-8") as f:
        return [model.model_validate_json(ln) for ln in f if ln.strip()]


def append_jsonl(path: Path, item: BaseModel) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(_line(item))
        f.flush()
        os.fsync(f.fileno())


def write_jsonl(path: Path, items: Iterable[BaseModel]) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.writelines(_line(i) for i in items)

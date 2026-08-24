from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path

from pydantic import ValidationError

from tiga.data.schema import BenchmarkRecord


def iter_records(path: Path | str) -> Iterator[BenchmarkRecord]:
    source = Path(path)
    with source.open(encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                yield BenchmarkRecord.model_validate_json(line)
            except (ValidationError, ValueError) as error:
                raise ValueError(
                    f"Invalid benchmark record in {source} at line {line_number}: {error}"
                ) from error


def load_records(path: Path | str) -> list[BenchmarkRecord]:
    return list(iter_records(path))


def write_records(path: Path | str, records: Iterable[BenchmarkRecord]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            for record in records:
                payload = record.model_dump(mode="json")
                temporary_file.write(
                    json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                )
                temporary_file.write("\n")
        os.replace(temporary_path, destination)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
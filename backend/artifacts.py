"""Utility helpers for writing pipeline artifacts to disk."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


class ArtifactRepository:
    """Store artifacts produced by the pipeline on the local filesystem."""

    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _write(self, payload: bytes, prefix: str, suffix: str) -> str:
        digest = hashlib.sha256(payload).hexdigest()
        location = self.base_dir / digest[:2] / digest[2:4]
        location.mkdir(parents=True, exist_ok=True)
        path = location / f"{prefix}-{digest}.{suffix}"
        path.write_bytes(payload)
        return str(path)

    def _write_named(self, payload: bytes, filename: str) -> str:
        path = self.base_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return str(path)

    def write_json(self, obj: Any, prefix: str, filename: str | None = None) -> str:
        payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if filename:
            return self._write_named(payload, filename)
        return self._write(payload, prefix, "json")

    def write_jsonl(
        self, lines: Iterable[dict[str, Any]], prefix: str, filename: str | None = None
    ) -> str:
        encoded = [json.dumps(line, sort_keys=True, separators=(",", ":")) for line in lines]
        payload = ("\n".join(encoded) + ("\n" if encoded else "")).encode("utf-8")
        if filename:
            return self._write_named(payload, filename)
        return self._write(payload, prefix, "jsonl")

    def write_text(self, text: str, prefix: str, suffix: str, filename: str | None = None) -> str:
        payload = text.encode("utf-8")
        if filename:
            return self._write_named(payload, filename)
        return self._write(payload, prefix, suffix)

    def write_parquet(self, df: pd.DataFrame, prefix: str, filename: str | None = None) -> str:
        buffer = io.BytesIO()
        suffix = "parquet"
        try:
            df.to_parquet(buffer, index=False)
            payload = buffer.getvalue()
        except (ImportError, ValueError):  # pragma: no cover - fallback when engine missing
            payload = df.to_json(orient="records").encode("utf-8")
            suffix = "json"
        if filename:
            target = Path(filename)
            if target.suffix:
                suffix = target.suffix.lstrip(".")
            return self._write_named(payload, filename)
        return self._write(payload, prefix, suffix)

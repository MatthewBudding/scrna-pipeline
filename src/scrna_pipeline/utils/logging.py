"""Structured (JSON-lines) logging.

Every record is one JSON object, so logs from Airflow tasks, Docker and local
runs can be grepped, shipped and parsed the same way. Context such as the
dataset, stage and artifact version is attached with ``bind``.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

_RESERVED = set(vars(logging.makeLogRecord({}))) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in vars(record).items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str | int = "INFO") -> None:
    root = logging.getLogger("scrna_pipeline")
    root.setLevel(level)
    if not any(getattr(h, "_scrna_json", False) for h in root.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(JsonFormatter())
        handler._scrna_json = True  # type: ignore[attr-defined]
        root.addHandler(handler)
    root.propagate = False


def get_logger(name: str, **context: Any) -> logging.LoggerAdapter:
    """Return a logger whose records always carry ``context`` as extra fields."""
    return _ContextAdapter(logging.getLogger(name), context)


class _ContextAdapter(logging.LoggerAdapter):
    def process(self, msg: Any, kwargs: Any) -> tuple[Any, Any]:
        kwargs["extra"] = {**self.extra, **kwargs.get("extra", {})}
        return msg, kwargs

    def bind(self, **context: Any) -> _ContextAdapter:
        return _ContextAdapter(self.logger, {**self.extra, **context})

"""Structured JSON logging for the whole pipeline.

Every log record is one JSON object on one line. This is not decoration: an
optimization campaign produces thousands of solver invocations across a
scheduler, and the only way to reconstruct what happened after the fact is
machine-readable logs joined on ``design_id`` / ``run_id``.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from typing import Any

_RESERVED = frozenset(
    logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys()
) | {"message", "asctime", "taskName"}


class JsonFormatter(logging.Formatter):
    """Render a :class:`logging.LogRecord` as a single-line JSON object.

    Any extra keyword passed via ``logger.info("msg", extra={...})`` is merged
    into the top level of the object, so context such as ``design_id`` or
    ``case_dir`` travels with the record.
    """

    converter = staticmethod(time.gmtime)

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S") + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = _coerce(value)
        if record.exc_info:
            payload["exc_type"] = record.exc_info[0].__name__ if record.exc_info[0] else None
            payload["traceback"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def _coerce(value: Any) -> Any:
    """Make a value JSON-serialisable without hiding it behind ``repr``."""
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    if isinstance(value, (list, tuple)):
        return [_coerce(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _coerce(v) for k, v in value.items()}
    return str(value)


def configure(level: str | int | None = None, stream: Any = None) -> None:
    """Install the JSON formatter on the root logger.

    Idempotent: calling twice replaces the handler rather than duplicating
    output. ``AEROLOOP_LOG_LEVEL`` overrides ``level`` when set.
    """
    resolved = os.environ.get("AEROLOOP_LOG_LEVEL") or level or "INFO"
    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(JsonFormatter())

    root = logging.getLogger()
    for existing in list(root.handlers):
        root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(resolved if isinstance(resolved, int) else str(resolved).upper())


def get_logger(name: str) -> logging.Logger:
    """Return a module logger. Use ``get_logger(__name__)``."""
    return logging.getLogger(name)

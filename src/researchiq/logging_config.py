from __future__ import annotations

import contextvars
import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Any

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id", default="-"
)

TEXT_FORMAT = (
    "%(asctime)s %(levelname)s %(name)s [%(request_id)s] %(message)s"
)


class RequestIdFilter(logging.Filter):
    """Attach the current request id to every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


class JsonFormatter(logging.Formatter):
    """Minimal dependency-free JSON log formatter."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(
    level: str | None = None,
    fmt: str | None = None,
    stream: Any = None,
) -> logging.Logger:
    """Configure the researchiq logger once, idempotently."""
    resolved_level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    resolved_format = (fmt or os.getenv("LOG_FORMAT", "text")).lower()
    target = stream if stream is not None else sys.stderr

    logger = logging.getLogger("researchiq")
    logger.setLevel(getattr(logging, resolved_level, logging.INFO))

    handler = None
    for existing in logger.handlers:
        if getattr(existing, "_researchiq_handler", False):
            handler = existing
            break
    if handler is None:
        handler = logging.StreamHandler(target)
        handler._researchiq_handler = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
        logger.propagate = False
    else:
        handler.setStream(target)

    if resolved_format == "json":
        formatter: logging.Formatter = JsonFormatter()
    else:
        formatter = logging.Formatter(TEXT_FORMAT)
    handler.setFormatter(formatter)
    if not any(isinstance(f, RequestIdFilter) for f in handler.filters):
        handler.addFilter(RequestIdFilter())

    return logger

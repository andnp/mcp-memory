from __future__ import annotations

import logging

_BASE_LOG_RECORD_KEYS = frozenset(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}


def build_log_data(record: logging.LogRecord):
    payload: dict[str, object] = {
        "pathname": record.pathname,
        "lineno": record.lineno,
        "module": record.module,
        "funcName": record.funcName,
        "process": record.process,
        "threadName": record.threadName,
    }
    if record.exc_info is not None:
        payload["exception"] = logging.Formatter().formatException(record.exc_info)

    extras = {
        key: _make_json_safe(value)
        for key, value in record.__dict__.items()
        if key not in _BASE_LOG_RECORD_KEYS
    }
    if extras:
        payload["extra"] = extras
    return payload


def _make_json_safe(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _make_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_make_json_safe(item) for item in value]
    return str(value)

import io
import json
import logging

from researchiq.logging_config import (
    JsonFormatter,
    RequestIdFilter,
    configure_logging,
    request_id_var,
)


def test_configure_logging_is_idempotent_and_json_parsable() -> None:
    stream = io.StringIO()
    logger = configure_logging(level="INFO", fmt="json", stream=stream)
    same_logger = configure_logging(level="DEBUG", fmt="json", stream=stream)

    assert logger is same_logger
    researchiq_handlers = [
        handler
        for handler in logger.handlers
        if getattr(handler, "_researchiq_handler", False)
    ]
    assert len(researchiq_handlers) == 1

    token = request_id_var.set("req-abc")
    try:
        logger.info("hello %s", "world")
    finally:
        request_id_var.reset(token)

    lines = [line for line in stream.getvalue().splitlines() if line.strip()]
    payload = json.loads(lines[-1])
    assert payload["message"] == "hello world"
    assert payload["request_id"] == "req-abc"
    assert payload["level"] == "INFO"
    assert payload["logger"] == "researchiq"


def test_json_formatter_includes_exception_info() -> None:
    formatter = JsonFormatter()
    try:
        raise ValueError("boom")
    except ValueError:
        record = logging.LogRecord(
            "researchiq.test",
            logging.ERROR,
            __file__,
            1,
            "failed",
            (),
            exc_info=__import__("sys").exc_info(),
        )
    record.request_id = "r1"
    payload = json.loads(formatter.format(record))

    assert payload["message"] == "failed"
    assert "ValueError: boom" in payload["exception"]


def test_request_id_filter_defaults_to_dash() -> None:
    record = logging.LogRecord(
        "researchiq.test",
        logging.INFO,
        __file__,
        1,
        "no request",
        (),
        None,
    )
    assert RequestIdFilter().filter(record) is True
    assert record.request_id == "-"

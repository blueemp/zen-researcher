"""Observability and logging setup."""

import logging
import sys
from typing import Optional
from contextlib import contextmanager

from structlog import configure, processors, stdlib, dev, types
from rich.logging import RichHandler

from ..config.settings import config


def setup_logging(
    log_level: Optional[str] = None,
    service_name: Optional[str] = None,
) -> types.BindableLogger:
    """Configure structlog for structured logging."""
    observability_config = config.observability

    # Configure standard logging
    logging.basicConfig(
        format="%(message)s",
        handlers=[RichHandler(rich_tracebacks=True, show_time=True)],
        level=log_level or observability_config.log_level,
    )

    # Configure structlog
    shared_processors = [
        stdlib.add_log_level,
        stdlib.add_logger_name,
        processors.TimeStamper(fmt="iso"),
        processors.StackInfoRenderer(),
        processors.format_exc_info,
    ]

    if observability_config.log_level.upper() == "DEBUG":
        shared_processors.append(dev.ConsoleRenderer())

    configure(
        processors=shared_processors
        + [
            stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        context_class=dict,
        logger_factory=stdlib.LoggerFactory(),
        wrapper_class=stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    # Get logger
    logger = logging.getLogger(service_name or observability_config.service_name)
    logger.setLevel(log_level or observability_config.log_level)

    return stdlib.BoundLogger(logger, {})


# Global logger instance
logger = setup_logging()


@contextmanager
def log_context(**kwargs):
    """Context manager for adding logging context."""
    global logger
    old_context = logger._context.copy()
    logger = logger.bind(**kwargs)
    try:
        yield
    finally:
        logger = logger.unbind(**kwargs).bind(**old_context)


class TraceContext:
    """Simple trace context for observability."""

    def __init__(self, operation: str, trace_id: Optional[str] = None):
        self.operation = operation
        self.trace_id = trace_id
        self.logger = logger.bind(operation=operation)

    def __enter__(self):
        self.logger.info("Operation started")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            self.logger.info("Operation completed successfully")
        else:
            self.logger.error("Operation failed", error=str(exc_val), error_type=exc_type.__name__)
        return False  # Don't suppress exceptions


def get_logger(name: Optional[str] = None):
    """Get a logger instance."""
    return logger.bind(logger=name or "zen-researcher")

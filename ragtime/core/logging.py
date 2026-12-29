"""
Logging configuration for the application.
"""

import json
import logging
import math
import re
import shutil
import sys
from typing import Optional

from ragtime.config import settings
from ragtime.core.performance import get_request_id
from ragtime.core.profiles import desktop_launch

# Custom Log Level
NOTICE = 25
logging.addLevelName(NOTICE, "NOTICE")

# ANSI Color Codes
BLUE = "\033[0;34m"
GREEN = "\033[0;32m"
YELLOW = "\033[1;33m"
RED = "\033[0;31m"
BOLD_RED = "\033[1;31m"
RESET = "\033[0m"

_AGENT_ACCESS_PATH_RE = re.compile(r"(/agent/w/)([^/?#]+)")
_SAFE_CONTENT_PROTECTION_FIELDS = (
    "direction",
    "outcome",
    "initial_ms",
    "queue_ms",
    "provider_ms",
    "release_recheck_ms",
    "audit_ms",
    "total_ms",
    "boundary_count",
)
_SAFE_CONTENT_PROTECTION_TEXT_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def redact_agent_access_path(value: str) -> str:
    """Redact only the bearer segment in /agent/w/{token} paths."""
    return _AGENT_ACCESS_PATH_RE.sub(r"\1[redacted]", str(value or ""))


class ColoredFormatter(logging.Formatter):
    """Custom formatter that adds colors to log records based on level."""

    # Keywords to highlight in message body
    # (Keyword, Color)
    KEYWORDS = [
        ("ERROR", RED),
        ("FAILED", RED),
        ("CRITICAL", BOLD_RED),
        ("WARNING", YELLOW),
        ("WARN", YELLOW),
        ("Exception", RED),
    ]

    # Base format matching the previous configuration
    FMT = "%(asctime)s | %(levelname)-8s | %(name)s | request_id=%(request_id)s | %(message)s"
    DATE_FMT = "%Y-%m-%d %H:%M:%S"

    FORMATS = {
        logging.DEBUG: BLUE + FMT + RESET,
        logging.INFO: FMT,
        NOTICE: "%(message)s",  # Message-only format: no timestamp, request_id, or prefix for startup banners
        logging.WARNING: YELLOW + FMT + RESET,
        logging.ERROR: RED + FMT + RESET,
        logging.CRITICAL: BOLD_RED + FMT + RESET,
    }

    def format(self, record: logging.LogRecord) -> str:
        if not hasattr(record, "request_id"):
            record.request_id = get_request_id() or "-"
        # Get standard formatted message
        log_fmt = self.FORMATS.get(record.levelno, self.FMT)
        formatter = logging.Formatter(log_fmt, datefmt=self.DATE_FMT)

        # Temporarily suppress exception/stack info then append the exception with custom coloring later
        record_exc_info = record.exc_info
        record_stack_info = getattr(record, "stack_info", None)
        record.exc_info = None
        record.stack_info = None

        formatted_message = formatter.format(record)

        content_protection = getattr(record, "content_protection", None)
        safe_content_protection = _safe_content_protection_timing(content_protection)
        if safe_content_protection:
            formatted_message += " content_protection=" + json.dumps(
                safe_content_protection,
                separators=(",", ":"),
            )

        # Restore exception/stack info
        record.exc_info = record_exc_info
        record.stack_info = record_stack_info

        # Highlight keywords
        level_color = self.get_level_color(record.levelno)
        for keyword, color in self.KEYWORDS:
            # Use word boundaries to prevent partial matches (e.g. WARN matching WARNINGS)
            # escape keyword to handle special chars safe
            pattern = rf"\b{re.escape(keyword)}\b"
            if re.search(pattern, formatted_message):
                # Color the keyword and then resume the level's base color
                replacement = f"{color}{keyword}{RESET}{level_color}"
                formatted_message = re.sub(pattern, replacement, formatted_message)

        # Append exception info colored
        if record.exc_info:
            # Cache the traceback text to avoid converting it multiple times
            if not record.exc_text:
                record.exc_text = formatter.formatException(record.exc_info)

        if record.exc_text:
            if formatted_message[-1:] != "\n":
                formatted_message += "\n"
            # Color each line individually so Docker log drivers preserve color
            colored_lines = [f"{level_color}{line}{RESET}" for line in record.exc_text.splitlines()]
            formatted_message += "\n".join(colored_lines)

        if record_stack_info:
            if formatted_message[-1:] != "\n":
                formatted_message += "\n"
            # Color each line individually so Docker log drivers preserve color
            stack_text = record_stack_info if isinstance(record_stack_info, str) else formatter.formatStack(record_stack_info)
            colored_lines = [f"{level_color}{line}{RESET}" for line in stack_text.splitlines()]
            formatted_message += "\n".join(colored_lines)

        return formatted_message

    def get_level_color(self, levelno: int) -> str:
        if levelno >= logging.CRITICAL:
            return BOLD_RED
        elif levelno >= logging.ERROR:
            return RED
        elif levelno >= logging.WARNING:
            return YELLOW
        elif levelno >= NOTICE:
            return RESET
        elif levelno >= logging.INFO:
            return RESET
        elif levelno >= logging.DEBUG:
            return BLUE
        return RESET


def _safe_content_protection_timing(value: object) -> dict[str, str | float | int]:
    """Return the small, payload-free timing subset allowed in console logs."""
    if not isinstance(value, dict):
        return {}

    safe: dict[str, str | float | int] = {}
    for field in _SAFE_CONTENT_PROTECTION_FIELDS:
        candidate = value.get(field)
        if field in {"direction", "outcome"}:
            if isinstance(candidate, str) and _SAFE_CONTENT_PROTECTION_TEXT_RE.fullmatch(candidate):
                safe[field] = candidate
        elif field == "boundary_count":
            if isinstance(candidate, int) and not isinstance(candidate, bool) and candidate >= 0:
                safe[field] = candidate
        elif isinstance(candidate, (int, float)) and not isinstance(candidate, bool) and math.isfinite(candidate):
            safe[field] = candidate
    return safe


class RequestCorrelationFilter(logging.Filter):
    """Attach the generated request correlation ID to logs emitted in its context."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = get_request_id() or "-"
        return True


class UvicornAccessFilter(logging.Filter):
    """
    Filter to downgrade noisy polling/health endpoints to DEBUG level.
    Preserves INFO level for actual resource access (audit trail).
    """

    # Endpoints that generate frequent polling requests
    QUIET_PATHS = {
        "/health",
        "/sessions/",  # Runtime session polling
        "/events",  # SSE event streams
        "/task",  # Task status polling
        "/task-state",  # Combined task state polling
        "/interrupted-task",  # Interrupted task polling
        "/interrupted-conversation-ids",  # Batch interrupted task polling
        "/conversation-state",  # Combined workspace conversation state polling
        "/workspaces/state-summary",  # Batched workspace state summary polling
    }

    @staticmethod
    def _contains_quiet_path_segment(message: str, path: str) -> bool:
        start = message.find(path)
        while start != -1:
            end = start + len(path)
            if path.endswith("/"):
                return True
            if end >= len(message) or message[end] in {'"', " ", "/", "?"}:
                return True
            start = message.find(path, start + 1)
        return False

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_agent_access_path(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(redact_agent_access_path(arg) if isinstance(arg, str) else arg for arg in record.args)
        elif isinstance(record.args, list):
            record.args = tuple(redact_agent_access_path(arg) if isinstance(arg, str) else arg for arg in record.args)
        message = record.getMessage()
        # Only downgrade GET requests to noisy polling endpoints
        if '"GET ' in message:
            if any(self._contains_quiet_path_segment(message, path) for path in self.QUIET_PATHS):
                record.levelno = logging.DEBUG
                record.levelname = "DEBUG"
                # If we are not in debug mode, suppress these now-debug logs
                if not settings.debug_mode:
                    return False
        return True


def setup_logging(name: Optional[str] = None) -> logging.Logger:
    """
    Set up and configure logging for the application.

    Args:
        name: Logger name. If None, returns root logger.

    Returns:
        Configured logger instance.
    """
    log_level = logging.DEBUG if settings.debug_mode else logging.INFO

    # Create handler with colored formatter
    handler = logging.StreamHandler(sys.stderr if desktop_launch() is not None else sys.stdout)
    handler.addFilter(RequestCorrelationFilter())
    handler.setFormatter(ColoredFormatter())

    # Configure root logger
    logging.basicConfig(
        level=log_level,
        handlers=[handler],
        force=True,  # Ensure we override any existing configuration
    )
    # Standardize Uvicorn logging to match application format
    for logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        log_obj = logging.getLogger(logger_name)
        log_obj.handlers = [handler]  # Replace default uvicorn handlers
        log_obj.propagate = False  # Prevent duplication to root

    # Add filter to downgrade GET requests to DEBUG level
    logging.getLogger("uvicorn.access").addFilter(UvicornAccessFilter())

    # Set third-party loggers to WARNING to reduce noise
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("langchain").setLevel(logging.WARNING)
    logging.getLogger("prisma").setLevel(logging.WARNING)
    # SSE library logs raw frames with \r\n characters
    logging.getLogger("sse_starlette").setLevel(logging.WARNING)
    # SSH/SFTP libraries - authentication success messages are noisy
    # logging.getLogger("paramiko").setLevel(logging.WARNING)
    # logging.getLogger("paramiko.transport").setLevel(logging.WARNING)
    # Async/network libraries
    # logging.getLogger("aiohttp").setLevel(logging.WARNING)
    # logging.getLogger("asyncio").setLevel(logging.WARNING)

    return logging.getLogger(name or "rag_api")


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance with the given name.

    Args:
        name: Logger name (typically __name__ of the module).

    Returns:
        Logger instance.
    """
    return logging.getLogger(name)


def get_ui_width(deduction: int = 45) -> int:
    """
    Get the width for UI separators, deducting the log prefix length.
    Returns terminal width - deduction.
    """
    # Default to 80 if cannot determine (e.g. piped output)
    term_width = shutil.get_terminal_size((80, 24)).columns
    # Ensure at least 10 chars
    return max(10, term_width - deduction)


# Default logger for the application
logger = setup_logging("rag_api")

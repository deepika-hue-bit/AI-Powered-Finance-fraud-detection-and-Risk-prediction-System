"""Custom exception utilities for consistent error reporting."""

from __future__ import annotations

import sys
from types import TracebackType
from typing import Optional


def error_message_detail(
    error: BaseException,
    error_detail: Optional[type[sys]] = None,
) -> str:
    """
    Build a detailed error message including file name and line number.

    Args:
        error: The raised exception instance.
        error_detail: Typically the ``sys`` module; used to read the traceback.

    Returns:
        A formatted error string with script path, line number, and message.
    """
    detail = error_detail or sys
    _, _, exc_tb = detail.exc_info()
    file_name = "unknown"
    line_number = -1

    if isinstance(exc_tb, TracebackType):
        file_name = exc_tb.tb_frame.f_code.co_filename
        line_number = exc_tb.tb_lineno

    return (
        f"Error occurred in script [{file_name}] "
        f"at line [{line_number}] "
        f"with message [{str(error)}]"
    )


class CustomException(Exception):
    """Project-wide exception that includes traceback context."""

    def __init__(
        self,
        error_message: str | BaseException,
        error_detail: Optional[type[sys]] = None,
    ) -> None:
        """
        Args:
            error_message: Human-readable message or nested exception.
            error_detail: Typically ``sys`` for traceback extraction.
        """
        if isinstance(error_message, BaseException):
            detailed = error_message_detail(error_message, error_detail)
        else:
            detailed = str(error_message)
            if error_detail is not None:
                # Preserve message and attach current traceback when available.
                _, _, exc_tb = error_detail.exc_info()
                if exc_tb is not None:
                    detailed = (
                        f"{error_message} | "
                        f"{error_message_detail(Exception(error_message), error_detail)}"
                    )

        super().__init__(detailed)
        self.error_message = detailed

    def __str__(self) -> str:
        return self.error_message

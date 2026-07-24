"""
Production-grade logging module.

Features:
- Console logging
- File logging
- Rotating log files
- Custom formatting
- Exception logging
- Windows-safe file rotation
- Duplicate handler prevention
- Configuration driven paths

Author:
Credit Card Fraud Detection Project
"""


import logging
import logging.handlers

from pathlib import Path
from datetime import datetime
from typing import Optional



# ==========================================================
# Log Format
# ==========================================================


LOG_FORMAT = (
    "%(asctime)s | "
    "%(levelname)s | "
    "%(name)s | "
    "%(filename)s:%(lineno)d | "
    "%(message)s"
)


DATE_FORMAT = "%Y-%m-%d %H:%M:%S"



# ==========================================================
# Global Handler Registry
# ==========================================================

_created_loggers = set()



# ==========================================================
# Create Logger Function
# ==========================================================


def get_logger(
    name: str,
    log_directory: str = "logs",
    log_level: int = logging.INFO,
    max_bytes: int = 10_485_760,
    backup_count: int = 5
) -> logging.Logger:
    """
    Creates and returns a configured logger.

    Parameters
    ----------
    name:
        Logger name.

    log_directory:
        Directory for log files.

    log_level:
        Logging level.

    max_bytes:
        Maximum log file size.

    backup_count:
        Number of backup files.

    Returns
    -------
    logging.Logger
        Configured logger.
    """


    # ------------------------------------------------------
    # Create log directory
    # ------------------------------------------------------

    log_path = Path(log_directory)

    log_path.mkdir(
        parents=True,
        exist_ok=True
    )



    # ------------------------------------------------------
    # Create Logger
    # ------------------------------------------------------

    logger = logging.getLogger(name)


    logger.setLevel(
        log_level
    )


    # IMPORTANT:
    # Prevent logs going to root logger
    logger.propagate = False



    # ------------------------------------------------------
    # Prevent duplicate handlers
    # ------------------------------------------------------

    if name in _created_loggers:

        return logger



    if logger.handlers:

        return logger



    # ------------------------------------------------------
    # Formatter
    # ------------------------------------------------------

    formatter = logging.Formatter(

        fmt=LOG_FORMAT,

        datefmt=DATE_FORMAT

    )



    # ------------------------------------------------------
    # Console Handler
    # ------------------------------------------------------

    console_handler = logging.StreamHandler()


    console_handler.setLevel(
        log_level
    )


    console_handler.setFormatter(
        formatter
    )



    # ------------------------------------------------------
    # Daily Log File
    # ------------------------------------------------------

    current_date = datetime.now().strftime(
        "%Y-%m-%d"
    )


    log_file = (
        log_path /
        f"fraud_detection_{current_date}.log"
    )



    # ------------------------------------------------------
    # Windows Safe Rotating Handler
    # ------------------------------------------------------

    file_handler = logging.handlers.RotatingFileHandler(

        filename=str(log_file),

        maxBytes=max_bytes,

        backupCount=backup_count,

        encoding="utf-8",

        delay=True

    )


    file_handler.setLevel(
        log_level
    )


    file_handler.setFormatter(
        formatter
    )



    # ------------------------------------------------------
    # Add Handlers
    # ------------------------------------------------------

    logger.addHandler(
        console_handler
    )


    logger.addHandler(
        file_handler
    )



    # Store logger creation

    _created_loggers.add(
        name
    )


    return logger





# ==========================================================
# Exception Logger
# ==========================================================


def log_exception(
    logger: logging.Logger,
    exception: Exception
) -> None:
    """
    Logs exception details with traceback.
    """


    logger.exception(
        f"Exception occurred: {exception}"
    )





# ==========================================================
# Close Logger Handlers
# ==========================================================


def close_logger(
    logger: logging.Logger
) -> None:
    """
    Safely closes logger handlers.

    Useful before application shutdown.
    """


    for handler in logger.handlers:

        handler.close()

        logger.removeHandler(
            handler
        )





# ==========================================================
# Default Project Logger
# ==========================================================


project_logger = get_logger(
    name="CreditCardFraudDetection"
)





# ==========================================================
# Test Execution
# ==========================================================


if __name__ == "__main__":


    logger = get_logger(
        "TestLogger"
    )


    logger.info(
        "Logging system initialized successfully"
    )


    logger.warning(
        "Warning message test"
    )


    try:

        result = 10 / 0


    except Exception as error:

        log_exception(
            logger,
            error
        )
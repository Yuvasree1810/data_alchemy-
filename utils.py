"""
utils.py
--------
Shared utilities for the Smart ETL Pipeline.
Responsibilities:
  - Centralized logging setup (all modules use this)
  - Config loading from YAML
  - Environment variable loading
  - Timing decorator for performance monitoring
"""

import logging
import os
import time
import yaml
from pathlib import Path
from dotenv import load_dotenv
from functools import wraps

# Load .env file variables into the environment at import time
load_dotenv()


def get_logger(name: str) -> logging.Logger:
    """
    Creates and returns a configured logger.
    Each module calls get_logger(__name__) to get its own named logger.
    All loggers write to BOTH the console AND a log file.
    """
    Path("logs").mkdir(exist_ok=True)

    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)-15s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler("logs/pipeline.log")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


def load_config(config_path: str = "config/config.yaml") -> dict:
    """
    Loads the YAML configuration file into a Python dictionary.
    """
    logger = get_logger(__name__)

    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        logger.info(f"Configuration loaded successfully from '{config_path}'")
        return config

    except FileNotFoundError:
        logger.error(f"Config file not found at '{config_path}'")
        raise

    except yaml.YAMLError as e:
        logger.error(f"Failed to parse YAML config: {e}")
        raise


def get_db_url() -> str:
    """
    Builds the database connection URL from environment variables.
    """
    user = os.getenv("DB_USER", "etl_user")
    password = os.getenv("DB_PASSWORD", "etl_pass")
    host = os.getenv("DB_HOST", "localhost")
    port = os.getenv("DB_PORT", "5432")
    db = os.getenv("DB_NAME", "etl_db")

    return f"postgresql://{user}:{password}@{host}:{port}/{db}"


def timer(func):
    """
    Decorator that logs the execution time of any function it wraps.

    Usage:
        @timer
        def my_function():
            ...
    """
    logger = get_logger("timer")

    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        logger.info(f"Starting: {func.__name__}()")
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info(f"Completed: {func.__name__}() in {elapsed:.3f}s")
        return result

    return wrapper


# ─── Quick self-test ───────────────────────────────────────────────
if __name__ == "__main__":
    log = get_logger("utils_test")
    log.debug("This is a DEBUG message (only in log file)")
    log.info("This is an INFO message (console + log file)")
    log.warning("This is a WARNING message")
    log.error("This is an ERROR message")

    config = load_config()
    log.info(f"API base URL from config: {config['api']['base_url']}")
    log.info(f"Anomaly z-score threshold: {config['anomaly']['z_score_threshold']}")
    log.info("utils.py is working correctly!")
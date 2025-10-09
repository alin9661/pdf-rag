"""Production logging configuration."""

import logging
import logging.config
import os
from typing import Dict, Any


def get_logging_config() -> Dict[str, Any]:
    """Get logging configuration for production."""
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    log_format = os.getenv("LOG_FORMAT", "json")

    config = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "standard": {
                "format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
            },
            "json": {
                "format": '{"timestamp": "%(asctime)s", "level": "%(levelname)s", "logger": "%(name)s", "message": "%(message)s"}'
            }
        },
        "handlers": {
            "default": {
                "level": log_level,
                "formatter": log_format,
                "class": "logging.StreamHandler",
                "stream": "ext://sys.stdout"
            }
        },
        "root": {
            "level": log_level,
            "handlers": ["default"]
        },
        "loggers": {
            "uvicorn": {
                "level": log_level,
                "handlers": ["default"],
                "propagate": False
            },
            "uvicorn.error": {
                "level": log_level,
                "handlers": ["default"],
                "propagate": False
            },
            "uvicorn.access": {
                "level": log_level,
                "handlers": ["default"],
                "propagate": False
            }
        }
    }

    return config


def setup_logging():
    """Setup logging for the application."""
    config = get_logging_config()
    logging.config.dictConfig(config)

    # Get logger
    logger = logging.getLogger(__name__)
    logger.info("Logging configured successfully")

    return logger
"""Application logging setup (console + rotating file) with env overrides.

Env vars:
  LOG_LEVEL=DEBUG|INFO|WARNING|ERROR|CRITICAL (default INFO)
  LOG_CONSOLE_LEVEL=... (default mirrors LOG_LEVEL)
  LOG_FILE=logs/app.log (relative to project root) or absolute path
  LOG_MAX_BYTES=5242880 (5MB)
  LOG_BACKUP_COUNT=5
"""
from __future__ import annotations

import logging
import logging.config
import os
from typing import Dict, Any


def _project_root() -> str:
    # file: backend/app/logging_config.py -> project root is three levels up
    return os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))


def _resolve_log_file(path: str | None) -> str:
    root = _project_root()
    if not path:
        path = os.path.join(root, 'logs', 'app.log')
    elif not os.path.isabs(path):
        path = os.path.join(root, path)
    # Ensure directory exists
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def setup_logging() -> None:
    level = os.getenv('LOG_LEVEL', 'INFO').upper()
    console_level = os.getenv('LOG_CONSOLE_LEVEL', level).upper()
    log_file = _resolve_log_file(os.getenv('LOG_FILE'))
    max_bytes = int(os.getenv('LOG_MAX_BYTES', '5242880'))  # 5MB
    backup_count = int(os.getenv('LOG_BACKUP_COUNT', '5'))

    config: Dict[str, Any] = {
        'version': 1,
        'disable_existing_loggers': False,
        'formatters': {
            'standard': {
                'format': '%(asctime)s | %(levelname)s | %(name)s:%(lineno)d | %(message)s',
                'datefmt': '%Y-%m-%dT%H:%M:%S%z',
            },
            'access': {
                'format': '%(asctime)s | %(levelname)s | %(name)s | %(message)s',
                'datefmt': '%Y-%m-%dT%H:%M:%S%z',
            },
        },
        'handlers': {
            'console': {
                'class': 'logging.StreamHandler',
                'level': console_level,
                'formatter': 'standard',
            },
            'file': {
                'class': 'logging.handlers.RotatingFileHandler',
                'level': level,
                'formatter': 'standard',
                'filename': log_file,
                'maxBytes': max_bytes,
                'backupCount': backup_count,
                'encoding': 'utf-8',
            },
        },
        'loggers': {
            '': {  # root
                'handlers': ['console', 'file'],
                'level': level,
                'propagate': False,
            },
            # 'uvicorn': {
            #     'handlers': ['console', 'file'],
            #     'level': level,
            #     'propagate': False,
            # },
            'uvicorn.error': {
                'handlers': ['console', 'file'],
                'level': level,
                'propagate': False,
            },
            # 'uvicorn.access': {
            #     'handlers': ['console', 'file'],
            #     'level': level,
            #     'propagate': False,
            # },
            'app': {
                'handlers': ['console', 'file'],
                'level': level,
                'propagate': False,
            },
        },
    }

    logging.config.dictConfig(config)

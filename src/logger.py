"""
Centralised logging configuration.

Usage:
    from src.logger import get_logger
    log = get_logger(__name__)
    log.info("Pipeline started")
"""

import logging
import sys
from pathlib import Path


_LOG_FILE = Path(__file__).resolve().parent.parent / "artifacts" / "reports" / "run.log"
_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

_FORMATTER = logging.Formatter(
    fmt="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

_file_handler = logging.FileHandler(_LOG_FILE, mode="a", encoding="utf-8")
_file_handler.setFormatter(_FORMATTER)

_stream_handler = logging.StreamHandler(sys.stdout)
_stream_handler.setFormatter(_FORMATTER)

_root = logging.getLogger("sainus")
_root.setLevel(logging.DEBUG)
if not _root.handlers:
    _root.addHandler(_stream_handler)
    _root.addHandler(_file_handler)

# Silence noisy third-party libs
for _noisy in ("matplotlib", "PIL", "urllib3", "shap", "numexpr"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the 'sainus' namespace."""
    return _root.getChild(name)

"""Resolve the same relative assets in a checkout, editable install or wheel."""
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parent
ASSETS = _PACKAGE / "_assets"
if not ASSETS.is_dir():
    ASSETS = _PACKAGE.parent

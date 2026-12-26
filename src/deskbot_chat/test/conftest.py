"""Prefer the source deskbot_voice tree over a stale install."""

import sys
from pathlib import Path

_voice = Path(__file__).resolve().parents[2] / 'deskbot_voice'
if _voice.is_dir():
    _path = str(_voice)
    if _path not in sys.path:
        sys.path.insert(0, _path)

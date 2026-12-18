"""Shared definitions for the cbm experiments. See README.md."""
from . import arena, epochs, events, motion, outputs, paths, place, sniff, sniff_signal, stats, units
from .epochs import label_epochs
from .events import load_events
from .paths import BAD_SESSIONS, Session, is_bad, list_sessions
from .place import PlaceMaps
from .units import load_units

__version__ = '0.1.0'

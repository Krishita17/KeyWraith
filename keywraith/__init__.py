"""KeyWraith: Adaptive BadUSB/HID attack emulation + behavioral endpoint detection.

A defensive-research toolkit that generates labeled human-vs-injected keystroke
data, extracts behavioral timing features, trains an EDR-style detector, and
red-teams that detector with an adaptive (humanized) injection attacker.

The offensive components exist solely to manufacture honest training data and to
stress-test the defense. See ``docs/threat_model.md`` for scope and ethics.
"""

from __future__ import annotations

__version__ = "0.1.0"
__author__ = "Krishita Sanjay Choksi"

from keywraith.synthetic import (
    KeystrokeStreamGenerator,
    HumanProfile,
    MachineProfile,
    Session,
)
from keywraith.features import extract_features, FEATURE_NAMES
from keywraith.detector import BehavioralDetector
from keywraith.baseline import SpeedThresholdBaseline
from keywraith.alert import build_alert, render_alert
from keywraith.attacker import AdaptiveAttacker
from keywraith.stream import StreamDetector

__all__ = [
    "__version__",
    "__author__",
    "KeystrokeStreamGenerator",
    "HumanProfile",
    "MachineProfile",
    "Session",
    "extract_features",
    "FEATURE_NAMES",
    "BehavioralDetector",
    "SpeedThresholdBaseline",
    "build_alert",
    "render_alert",
    "AdaptiveAttacker",
    "StreamDetector",
]

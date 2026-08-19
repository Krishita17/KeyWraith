"""EDR-style explainable endpoint alert.

Turns a detector verdict on a session into an operator-readable alert: what
fired, the evidence in plain units, and the top contributing features. This is
the actual defensive deliverable -- an analyst should be able to read one alert
and understand *why* the endpoint thinks a keyboard is a ghost.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import json

from keywraith.detector import BehavioralDetector, Explanation
from keywraith.features import extract_features
from keywraith.synthetic import Session

# Reference human medians, for "vs human" context lines in the alert.
HUMAN_REFERENCE = {
    "iki_cv": 0.55,
    "iki_mean_ms": 170.0,
    "correction_rate": 0.02,
    "typing_speed_cps": 5.5,
    "frac_iki_sub20ms": 0.0,
}

_FEATURE_UNITS = {
    "iki_mean_ms": "ms",
    "iki_std_ms": "ms",
    "iki_median_ms": "ms",
    "iki_min_ms": "ms",
    "iki_iqr_ms": "ms",
    "dwell_mean_ms": "ms",
    "flight_mean_ms": "ms",
    "longest_pause_ms": "ms",
    "typing_speed_cps": "cps",
}


@dataclass
class Alert:
    session_id: str
    verdict: str
    severity: str
    score: float
    summary: str
    evidence: dict
    top_features: list
    recommended_action: str

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(asdict(self), indent=indent)


def _severity(score: float) -> str:
    if score >= 0.9:
        return "critical"
    if score >= 0.7:
        return "high"
    if score >= 0.5:
        return "medium"
    return "informational"


def build_alert(
    session: Session,
    detector: BehavioralDetector,
    threshold: float = 0.5,
) -> Alert:
    """Score a session and package a full endpoint alert."""
    expl: Explanation = detector.score_session(session, threshold=threshold)
    feats = extract_features(session)

    n = session.n_keys
    dur_s = session.duration_ms / 1000.0
    summary = (
        f"{expl.verdict.upper()} keystroke stream: {n} keys in {dur_s:.2f}s "
        f"(speed {feats['typing_speed_cps']:.1f} cps), IKI CV "
        f"{feats['iki_cv']:.3f} vs human median {HUMAN_REFERENCE['iki_cv']:.2f}, "
        f"{feats['correction_rate']*100:.1f}% corrections, "
        f"{feats['frac_iki_sub20ms']*100:.0f}% of keystrokes <20ms apart."
    )

    evidence = {
        "n_keys": n,
        "duration_s": round(dur_s, 3),
        "typing_speed_cps": round(feats["typing_speed_cps"], 2),
        "iki_mean_ms": round(feats["iki_mean_ms"], 2),
        "iki_cv": round(feats["iki_cv"], 4),
        "frac_iki_sub20ms": round(feats["frac_iki_sub20ms"], 3),
        "correction_rate": round(feats["correction_rate"], 4),
        "pause_count": int(feats["pause_count"]),
        "mode_hint": session.mode,
    }

    top = []
    for name, value, contrib in expl.top_features:
        unit = _FEATURE_UNITS.get(name, "")
        top.append(
            {
                "feature": name,
                "value": round(value, 4),
                "unit": unit,
                "direction": "pushes-injected" if contrib > 0 else "pushes-human",
                "contribution": round(contrib, 4),
            }
        )

    if expl.verdict == "injected":
        action = (
            "Isolate the host session and review the connected HID device; "
            "correlate with USB enumeration logs at alert time."
        )
    else:
        action = "No action; typing cadence is consistent with a human operator."

    return Alert(
        session_id=session.session_id,
        verdict=expl.verdict,
        severity=_severity(expl.score) if expl.verdict == "injected" else "informational",
        score=round(expl.score, 4),
        summary=summary,
        evidence=evidence,
        top_features=top,
        recommended_action=action,
    )


def render_alert(alert: Alert) -> str:
    """Render an alert as a compact, human-readable console block."""
    lines = []
    banner = f"  KEYWRAITH ENDPOINT ALERT  [{alert.severity.upper()}]  "
    lines.append("=" * len(banner))
    lines.append(banner)
    lines.append("=" * len(banner))
    lines.append(f"session   : {alert.session_id}")
    lines.append(f"verdict   : {alert.verdict}   (P(injected)={alert.score:.3f})")
    lines.append("")
    lines.append("summary:")
    lines.append(f"  {alert.summary}")
    lines.append("")
    lines.append("top contributing features:")
    for f in alert.top_features:
        unit = f" {f['unit']}" if f["unit"] else ""
        lines.append(
            f"  - {f['feature']:<20} = {f['value']}{unit:<4}  ({f['direction']})"
        )
    lines.append("")
    lines.append(f"recommended action:\n  {alert.recommended_action}")
    lines.append("=" * len(banner))
    return "\n".join(lines)

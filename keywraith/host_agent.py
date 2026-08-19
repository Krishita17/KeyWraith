"""Tier 2 host-side keystroke capture agent.

Records the raw signal an EDR would see: per-key down/up timestamps at high
resolution, streamed to an NDJSON session log. This is the bridge from the
synthetic Tier 1 pipeline to real hardware -- feed the Flipper's injection into
a host you own, capture it here, auto-label with :mod:`keywraith.labeling`, and
the exact same feature/detector code applies.

Capture uses the optional ``pynput`` dependency. It is imported lazily so the
rest of KeyWraith runs with no GUI/keyboard-hook stack installed. Only timing
and a coarse keycode *class* are persisted -- never the literal character --
honoring the privacy rule in ``docs/threat_model.md``.

Run:
    python -m keywraith.host_agent --out data/capture.ndjson --seconds 60
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Optional

from keywraith.synthetic import KeyEvent, Session


def _keycode_class(key) -> str:
    """Map a pynput key to a coarse, non-identifying class."""
    try:
        from pynput.keyboard import Key, KeyCode
    except Exception:  # pragma: no cover - only when pynput missing
        return "letter"
    if key == Key.backspace:
        return "backspace"
    if key == Key.space:
        return "space"
    if isinstance(key, KeyCode) and key.char is not None:
        c = key.char
        if c.isdigit():
            return "digit"
        if c.isalpha():
            return "letter"
        return "punct"
    return "punct"


def capture(seconds: float, session_id: Optional[str] = None) -> Session:
    """Capture a single session of live typing for ``seconds`` seconds.

    Requires ``pynput`` (``pip install pynput``) and OS accessibility
    permission. Only ever run this on a host you own; see the threat model.
    """
    try:
        from pynput import keyboard
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "host capture requires 'pynput' (pip install pynput) and OS "
            "accessibility permission"
        ) from exc

    t0 = time.perf_counter()
    down_at: dict = {}
    events: list[KeyEvent] = []

    def on_press(key):
        if key not in down_at:
            down_at[key] = (time.perf_counter() - t0) * 1000.0

    def on_release(key):
        now = (time.perf_counter() - t0) * 1000.0
        d = down_at.pop(key, now)
        events.append(
            KeyEvent(
                down_ms=d,
                up_ms=now,
                keycode_class=_keycode_class(key),
                is_correction=_keycode_class(key) == "backspace",
            )
        )

    with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
        stop_at = time.perf_counter() + seconds
        while time.perf_counter() < stop_at:
            time.sleep(0.05)
        listener.stop()

    events.sort(key=lambda e: e.down_ms)
    return Session(
        session_id=session_id or f"capture-{int(time.time())}",
        label="unlabeled",
        mode="unknown",
        events=events,
        meta={"source": "host_agent", "capture_epoch_ms": time.time() * 1000.0},
    )


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="KeyWraith host keystroke capture agent")
    ap.add_argument("--out", required=True, help="output NDJSON path")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--session-id", default=None)
    args = ap.parse_args(argv)

    print(f"[keywraith] capturing for {args.seconds:.0f}s on a host you own ...")
    session = capture(args.seconds, args.session_id)
    with open(args.out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(session.to_dict()) + "\n")
    print(f"[keywraith] wrote {session.n_keys} events -> {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())

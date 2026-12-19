"""
Executed process outcomes of a lab run, kept for the recording, so that a recorded run can be read as a scientific
object: which model decided each outcome, and with which of the model's own quantities (approved by Michael,
2026-12-19, for CRAMERA2's episode explanations).

An OutcomeLog belongs to the hidden true avocado (cram/avocado_pr2_demo.py TrueAvocado). Every outcome computed on
the TRUE fruit is appended to it; the robot's mental simulation on imagined fruit (belief particles) never is.
cram/avocado_lab.py complete() writes the log into the recording's scene.json as "processOutcomes", one entry per
executed outcome:

    seq, t            order and wall-clock time (t places the outcome in a vignette scene's [t0, t1])
    action, ok, outcome, measured, truth, events
                      the ProcessOutcome as the model returned it; ``truth`` holds the model's own quantities, e.g.
                      for twist_apart T_needed_Nm, T_bridge_Nm, p_clean, the interface that cracked
    stage             the fruit's ripeness stage when the outcome was computed
    model             {module, commit, uncommitted}: the module that computed it and its version in this repository

No CRAM import here: the log is usable (and tested) on its own.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
_VERSIONS: Dict[str, dict] = {}


def model_version(module: str) -> dict:
    """The module's last commit in this repository and whether it has uncommitted changes (cached per process)."""
    if module not in _VERSIONS:
        def git(*args):
            try:
                return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                                      timeout=10).stdout.strip()
            except (OSError, subprocess.SubprocessError):
                return ""
        _VERSIONS[module] = dict(module=module, commit=git("log", "-1", "--format=%h", "--", module) or None,
                                 uncommitted=bool(git("status", "--porcelain", "--", module)))
    return _VERSIONS[module]


def _plain(x: Any) -> Any:
    """JSON-safe copy: numpy scalars and arrays become Python numbers and lists, other objects their str."""
    def default(o):
        if hasattr(o, "tolist"):
            return o.tolist()
        if hasattr(o, "item"):
            return o.item()
        return str(o)
    return json.loads(json.dumps(x, default=default))


class OutcomeLog:
    """The executed outcomes of one true fruit, in order."""

    def __init__(self):
        self.entries: List[dict] = []

    def add(self, out: Any, module: str, stage: Optional[float] = None, action: Optional[str] = None, **context):
        """Append one executed outcome and return ``out`` unchanged, so a call can be wrapped in place:
        ``out = log.add(PRC.twist_apart(...), "food/avocado_process.py", stage)``. ``out`` is a ProcessOutcome
        (or anything with ``as_dict``) or a dict with ok/outcome/measured/truth (e.g. peel_regulated's)."""
        d = out.as_dict() if hasattr(out, "as_dict") else dict(out)
        self.entries.append(_plain(dict(
            seq=len(self.entries), t=time.time(), action=action or d.get("action"), ok=d.get("ok"),
            outcome=d.get("outcome"), measured=d.get("measured", {}), truth=d.get("truth", {}),
            events=d.get("events", []), stage=stage, model=model_version(module), **context)))
        return out

    def to_json(self) -> List[dict]:
        return list(self.entries)

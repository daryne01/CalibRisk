"""Protocol lock: SHA-256 manifest of everything that determines test-seed results.

`write_lock()` is run once, at protocol freeze. `verify_lock()` recomputes the hashes; test seeds
(>= 1000) can only be run while every locked file is byte-identical to the frozen manifest. Any later
change to locked code must be recorded as a protocol deviation, and the lock is then *not* rewritten
silently: `write_lock` refuses to overwrite an existing manifest unless `allow_overwrite=True`
(which must be logged in research/registers/decision_log.md).

This is tamper-evidence inside a local folder, not cryptographic proof to third parties: without a
version-control history or an external timestamp, the manifest could itself be regenerated.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK_FILE = ROOT / "research" / "protocol_lock.json"
LOCKED_GLOBS = [
    "calibrisk/**/*.py",
    "configs/*.yaml",
    "experiments/phase4_run.py",
    "research/protocol_v1.0.md",
    "research/hypotheses.md",
    "research/frozen_selection.json",
    "pyproject.toml",
]


def _files() -> list[Path]:
    out = set()
    for g in LOCKED_GLOBS:
        out.update(p for p in ROOT.glob(g) if p.is_file() and "__pycache__" not in p.parts)
    return sorted(out)


def _sha(p: Path) -> str:
    # normalise line endings so the hash does not depend on checkout settings
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def current_manifest() -> dict[str, str]:
    return {p.relative_to(ROOT).as_posix(): _sha(p) for p in _files()}


def write_lock(protocol_version: str = "1.0", allow_overwrite: bool = False) -> dict:
    if LOCK_FILE.exists() and not allow_overwrite:
        raise FileExistsError("protocol lock already exists; record a deviation before overwriting")
    from .experiment import environment_info

    lock = {"protocol_version": protocol_version, "frozen_utc": datetime.now(timezone.utc).isoformat(),
            "environment": environment_info(), "files": current_manifest()}
    LOCK_FILE.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    return lock


def verify_lock(lock_file: Path | None = None) -> tuple[bool, list[str]]:
    lf = Path(lock_file or LOCK_FILE)
    if not lf.exists():
        return False, ["no protocol lock: the protocol has not been frozen"]
    frozen = json.loads(lf.read_text(encoding="utf-8"))["files"]
    now = current_manifest()
    problems = [f"changed: {k}" for k in frozen if k in now and now[k] != frozen[k]]
    problems += [f"missing: {k}" for k in frozen if k not in now]
    problems += [f"added (unlocked): {k}" for k in now if k not in frozen]
    return not problems, problems

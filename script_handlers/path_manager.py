from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from lib.utils import ensure_dir


def format_subject(subject_id: int) -> str:
    return f"sub-{int(subject_id):02d}"


def format_session(session_id: int) -> str:
    return f"ses-{int(session_id):02d}"


def subject_session_prefix(subject_id: int, session_id: int) -> str:
    subj = format_subject(subject_id)
    sess = format_session(session_id)
    return f"{subj}_{sess}"


def build_subject_session_dir(base_dir: Path | str, subject_id: int, session_id: int, create_dir: bool = False) -> Path:
    path = Path(base_dir) / format_subject(subject_id) / format_session(session_id)
    if create_dir:
        ensure_dir(str(path))
    return path


def build_subject_session_file(base_dir: Path | str, subject_id: int, session_id: int, suffix: str, create_dir: bool = False) -> Path:
    folder = build_subject_session_dir(base_dir, subject_id, session_id, create_dir=create_dir)
    return folder / f"{subject_session_prefix(subject_id, session_id)}{suffix}"


def build_subject_file(base_dir: Path | str, subject_id: int, suffix: str, create_dir: bool = False) -> Path:
    folder = Path(base_dir)
    if create_dir:
        ensure_dir(str(folder))
    return folder / f"S{int(subject_id):02d}_{suffix}"


def build_group_file(base_dir: Path | str, suffix: str, create_dir: bool = False) -> Path:
    folder = Path(base_dir)
    if create_dir:
        ensure_dir(str(folder))
    return folder / f"GROUP_{suffix}"


def build_run_id(prefix: str = "run") -> str:
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{ts}"


def _to_serializable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_serializable(v) for v in value]
    return value


def build_config_fingerprint(config_dict: dict[str, Any], ignored_keys: Iterable[str] | None = None, length: int = 10) -> str:
    ignore = set(ignored_keys or [])
    clean = {k: _to_serializable(v) for k, v in config_dict.items() if k not in ignore}
    payload = json.dumps(clean, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:length]

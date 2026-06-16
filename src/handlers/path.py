from __future__ import annotations
import os
from pathlib import Path
from typing import Any


def ensure_dir(dir_name: str) -> None:
    if not os.path.exists(dir_name):
        os.makedirs(dir_name)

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
    folder = Path(base_dir) / "aux"
    if create_dir:
        ensure_dir(str(folder))
    return folder / f"S{int(subject_id):02d}_{suffix}"


def build_group_file(base_dir: Path | str, suffix: str, create_dir: bool = False) -> Path:
    folder = Path(base_dir)
    if create_dir:
        ensure_dir(str(folder))
    return folder / f"GROUP_{suffix}"

def _to_serializable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_serializable(v) for v in value]
    return value

def build_common_cfg_file(base_dir: Path | str, name: str, suffix: str, new_repo: str = "", create_dir: bool = True) -> Path:
    folder = Path(base_dir)
    if new_repo != "":
        folder = folder / new_repo
    if create_dir:
        ensure_dir(str(folder))
    return folder / f"{name}_{suffix}"

def build_common_cfg_dir(base_dir: Path | str, new_repo: str = "", create_dir: bool = True) -> Path:
    folder = Path(base_dir)
    if new_repo != "":
        folder = folder / new_repo
    if create_dir:
        ensure_dir(str(folder))
    return folder

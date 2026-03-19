from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, List

from script_handlers.config_handler import Configuration, PreProcessingConfiguration
from script_handlers.path_manager import build_subject_session_file, format_session, format_subject


class ValidationError(RuntimeError):
    pass


def _config_to_dict(config: Any) -> Dict[str, Any]:
    if is_dataclass(config):
        return asdict(config)
    if hasattr(config, "__dict__"):
        return dict(config.__dict__)
    return {"repr": repr(config)}


def validate_analysis_inputs(config: Configuration) -> List[str]:
    missing: List[str] = []
    base = Path(config.data_path) / "derivatives" / (config.data_type or "")

    for subject in config.subjects:
        subj = format_subject(subject)
        for session in config.sessions:
            sess = format_session(session)
            prefix = base / subj / sess / f"{subj}_{sess}"
            eeg_file = Path(f"{prefix}_eeg-epo.fif")
            events_file = Path(f"{prefix}_events.dat")

            if not eeg_file.exists():
                missing.append(str(eeg_file))
            if not events_file.exists():
                missing.append(str(events_file))

    return missing


def validate_preprocessing_inputs(
    config: PreProcessingConfiguration,
    require_annotations: bool = True,
    require_ica: bool = False,
    require_filtered_raw: bool = False,
) -> List[str]:
    missing: List[str] = []

    for subject in config.subjects:
        for session in config.sessions:
            if require_annotations:
                annot_file = build_subject_session_file(config.data_dir, subject, session, "_annotations_and_bads.npy")
                if not annot_file.exists():
                    missing.append(str(annot_file))

            if require_ica:
                ica_file = build_subject_session_file(config.ica_dir, subject, session, "_excluded_ica.fif")
                mouth_file = build_subject_session_file(config.ica_dir, subject, session, "mouth_excluded.npy")
                if not ica_file.exists():
                    missing.append(str(ica_file))
                if not mouth_file.exists():
                    missing.append(str(mouth_file))

            if require_filtered_raw:
                filtered_raw = build_subject_session_file(config.data_dir, subject, session, "raw_filtered_eeg.fif")
                if not filtered_raw.exists():
                    missing.append(str(filtered_raw))

    return missing


def raise_if_missing(missing_paths: List[str], context: str) -> None:
    if not missing_paths:
        return

    preview = "\n".join(missing_paths[:20])
    remaining = len(missing_paths) - min(len(missing_paths), 20)
    suffix = f"\n... and {remaining} more" if remaining > 0 else ""
    raise ValidationError(f"Missing required files for {context}:\n{preview}{suffix}")


def config_snapshot(config: Any) -> Dict[str, Any]:
    return _config_to_dict(config)

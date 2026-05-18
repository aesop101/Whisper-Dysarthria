import os
from pathlib import Path
from typing import List

ADAPTER_MARKER = "adapter_config.json"  


def list_patients(ckts_dir: str) -> List[str]:
    root = Path(ckts_dir)
    if not root.exists():
        return []
    return sorted(
        d.name
        for d in root.iterdir()
        if d.is_dir() and (d / ADAPTER_MARKER).exists()
    )


def adapter_path(patient_id: str, ckts_dir: str) -> str:
    return os.path.join(ckts_dir, patient_id)


def validate_patient(patient_id: str, ckts_dir: str) -> None:
    path = Path(adapter_path(patient_id, ckts_dir))
    if not path.exists():
        raise FileNotFoundError(
            f"No adapter directory for patient '{patient_id}' in '{ckts_dir}'. "
            f"Available: {list_patients(ckts_dir)}"
        )
    if not (path / ADAPTER_MARKER).exists():
        raise FileNotFoundError(
            f"Adapter directory '{path}' exists but is missing '{ADAPTER_MARKER}'. "
            "The adapter may not have been saved correctly."
        )

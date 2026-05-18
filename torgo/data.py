from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from datasets import Audio, Dataset, load_dataset

from .config import DYSARTHRIC_SPEAKERS


def load_torgo_dysarthric(hf_token: Optional[str] = None) -> Dict[str, Dataset]:
    print("Downloading abnerh/TORGO-database ...")
    raw = load_dataset("abnerh/TORGO-database", token=hf_token)

    full = _merge_splits(raw)

    text_col = _find_col(full.column_names, ["text", "transcription", "sentence", "transcript"])
    print(f"Columns: {full.column_names}  |  text='{text_col}'")

    raw = full.cast_column("audio", Audio(decode=False))
    paths       = [row["audio"].get("path", "") for row in raw]
    speaker_ids = [p.split("_")[0].upper() if p else "UNKNOWN" for p in paths]
    full = full.add_column("speaker_id", speaker_ids)

    if text_col != "text":
        full = full.rename_column(text_col, "text")

    from collections import defaultdict
    idx_map: Dict[str, List[int]] = defaultdict(list)
    for i, spk in enumerate(speaker_ids):
        idx_map[spk].append(i)

    out: Dict[str, Dataset] = {}
    for spk in DYSARTHRIC_SPEAKERS:
        indices = idx_map.get(spk, [])
        if not indices:
            print(f"  [skip] {spk} — no samples found")
            continue
        spk_ds = full.select(indices)
        print(f"  {spk}: {len(spk_ds)} samples")
        out[spk] = spk_ds

    return out


def train_val_split(ds: Dataset, val_ratio: float = 0.2, seed: int = 42) -> Tuple[Dataset, Dataset]:
    split = ds.train_test_split(test_size=val_ratio, seed=seed)
    return split["train"], split["test"]


def make_feature_datasets(
    train_ds: Dataset,
    val_ds: Dataset,
    processor,
    speaker_id: str,
) -> Tuple[Dataset, Dataset]:
    train_ds = train_ds.cast_column("audio", Audio(decode=False))
    val_ds   = val_ds.cast_column("audio", Audio(decode=False))

    _prepare = _make_prepare_fn(processor)
    keep = {"input_features", "labels"}

    train_data = train_ds.map(
        _prepare,
        remove_columns=[c for c in train_ds.column_names if c not in keep],
        desc=f"{speaker_id} train features",
    )
    val_data = val_ds.map(
        _prepare,
        remove_columns=[c for c in val_ds.column_names if c not in keep],
        desc=f"{speaker_id} val features",
    )
    return train_data, val_data



def _merge_splits(ds_dict) -> Dataset:
    splits = list(ds_dict.values())
    full = splits[0]
    for s in splits[1:]:
        full = Dataset.from_dict({k: full[k] + s[k] for k in full.column_names})
    return full


def _find_col(columns: List[str], candidates: List[str]) -> str:
    for c in candidates:
        if c in columns:
            return c
    raise ValueError(f"None of {candidates} found in {columns}")


def _make_prepare_fn(processor):
    import io
    import soundfile as sf
    import torchaudio

    def prepare_dataset(batch):
        audio = batch["audio"]
        if isinstance(audio, dict) and "bytes" in audio:
            raw_bytes = audio["bytes"]
            if raw_bytes is not None:
                array, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            else:
                array, sr = sf.read(audio["path"], dtype="float32")
        elif isinstance(audio, dict) and "array" in audio:
            array, sr = audio["array"], audio["sampling_rate"]
        else:
            array, sr = np.array(audio), 16000

        if array.ndim > 1:
            array = array.mean(axis=1)

        if sr != 16000:
            wav = torch.tensor(array).unsqueeze(0).float()
            array = torchaudio.transforms.Resample(sr, 16000)(wav).squeeze().numpy()

        batch["input_features"] = processor.feature_extractor(
            array, sampling_rate=16000
        ).input_features[0]
        batch["labels"] = processor.tokenizer(batch["text"]).input_ids
        return batch

    return prepare_dataset

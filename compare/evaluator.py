import gc

import numpy as np
import torch
import torchaudio
import evaluate
from datasets import Audio, Dataset
from peft import PeftModel
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
)
from transformers.models.whisper.english_normalizer import BasicTextNormalizer

_wer_metric  = evaluate.load("wer")
_normalizer  = BasicTextNormalizer()


def _load_model(adapter_dir: str, base_model_id: str):
    base = WhisperForConditionalGeneration.from_pretrained(
        base_model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    processor = WhisperProcessor.from_pretrained(adapter_dir)
    return model, processor


def _audio_to_array(sample) -> np.ndarray:
    import io, soundfile as sf
    if isinstance(sample, dict) and "bytes" in sample:
        raw_bytes = sample["bytes"]
        if raw_bytes is not None:
            array, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        else:
            array, sr = sf.read(sample["path"], dtype="float32")
        if array.ndim > 1:
            array = array.mean(axis=1)
    elif isinstance(sample, dict) and "array" in sample:
        array, sr = sample["array"], sample["sampling_rate"]
    elif isinstance(sample, str):
        wav, sr = torchaudio.load(sample)
        if sr != 16000:
            wav = torchaudio.transforms.Resample(sr, 16000)(wav)
        return wav.mean(0).numpy() if wav.shape[0] > 1 else wav.squeeze().numpy()
    else:
        array, sr = np.array(sample), 16000

    if sr != 16000:
        wav = torch.tensor(array).unsqueeze(0).float()
        array = torchaudio.transforms.Resample(sr, 16000)(wav).squeeze().numpy()
    return np.array(array, dtype=np.float32)


def _transcribe(model, processor, array: np.ndarray) -> str:
    inputs = processor.feature_extractor(
        array, sampling_rate=16000, return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        feats = inputs.input_features.to(next(model.parameters()).dtype)
        generated = model.generate(input_features=feats)

    return processor.tokenizer.decode(generated[0], skip_special_tokens=True)


def _compute_wer(predictions: list[str], references: list[str]) -> float:
    norm_preds = [_normalizer(p) for p in predictions]
    norm_refs  = [_normalizer(r) for r in references]
    filtered = [(p, r) for p, r in zip(norm_preds, norm_refs) if r.strip()]
    if not filtered:
        return 0.0
    p_list, r_list = zip(*filtered)
    return round(100 * _wer_metric.compute(predictions=list(p_list), references=list(r_list)), 2)


def evaluate_baseline(
    adapter_dir: str,
    base_model_id: str,
    test_ds: Dataset,
) -> dict:
    test_ds = test_ds.cast_column("audio", Audio(decode=False))
    model, processor = _load_model(adapter_dir, base_model_id)

    predictions, references = [], []
    for sample in test_ds:
        array = _audio_to_array(sample["audio"])
        pred  = _transcribe(model, processor, array)
        predictions.append(pred)
        references.append(sample["text"])

    wer = _compute_wer(predictions, references)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {"wer": wer, "predictions": predictions, "references": references}

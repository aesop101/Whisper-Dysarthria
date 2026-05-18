import os

import numpy as np
import torch
import torchaudio
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from .config import TrainConfig


def load_speaker_model(speaker_id: str, cfg: TrainConfig):
    adapter_dir = os.path.join(cfg.output_dir, speaker_id)

    processor = WhisperProcessor.from_pretrained(adapter_dir)

    base = WhisperForConditionalGeneration.from_pretrained(
        cfg.model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    return model, processor


def transcribe(audio_path: str, speaker_id: str, cfg: TrainConfig) -> str:
    model, processor = load_speaker_model(speaker_id, cfg)

    wav, sr = torchaudio.load(audio_path)
    if sr != 16000:
        wav = torchaudio.transforms.Resample(sr, 16000)(wav)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    array = wav.squeeze().numpy()

    inputs = processor.feature_extractor(array, sampling_rate=16000, return_tensors="pt")
    inputs = inputs.to(model.device)

    with torch.no_grad():
        feats = inputs.input_features.to(next(model.parameters()).dtype)
        generated = model.generate(input_features=feats)

    return processor.tokenizer.decode(generated[0], skip_special_tokens=True)


def batch_transcribe(audio_paths: list[str], speaker_id: str, cfg: TrainConfig) -> list[str]:
    model, processor = load_speaker_model(speaker_id, cfg)
    results = []
    for path in audio_paths:
        wav, sr = torchaudio.load(path)
        if sr != 16000:
            wav = torchaudio.transforms.Resample(sr, 16000)(wav)
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        array = wav.squeeze().numpy()
        inputs = processor.feature_extractor(array, sampling_rate=16000, return_tensors="pt")
        inputs = inputs.to(model.device)
        with torch.no_grad():
            generated = model.generate(input_features=inputs.input_features.to(next(model.parameters()).dtype))
        results.append(processor.tokenizer.decode(generated[0], skip_special_tokens=True))
    return results

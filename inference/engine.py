import os
from typing import Optional

import numpy as np
import torch
import torchaudio
from peft import PeftModel
from transformers import BitsAndBytesConfig, WhisperForConditionalGeneration, WhisperProcessor

from .registry import adapter_path, validate_patient


class InferenceEngine:
    def __init__(
        self,
        ckts_dir: str,
        model_id: str = "openai/whisper-large-v3-turbo",
        device: Optional[str] = None,
    ):
        self.ckts_dir   = ckts_dir
        self.model_id   = model_id
        self.device     = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._processor: Optional[WhisperProcessor] = None
        self._model: Optional[PeftModel] = None
        self._active_patient: Optional[str] = None
        self._loaded_adapters: set[str] = set()

    def transcribe(self, patient_id: str, audio_input) -> str:
        validate_patient(patient_id, self.ckts_dir)
        self._ensure_base_model()
        self._switch_adapter(patient_id)

        array = self._to_array(audio_input)
        return self._run_inference(array)

    @property
    def active_patient(self) -> Optional[str]:
        return self._active_patient

    @property
    def loaded_patients(self) -> list[str]:
        return sorted(self._loaded_adapters)

    def unload(self) -> None:
        """Release GPU memory."""
        del self._model
        self._model = None
        self._active_patient = None
        self._loaded_adapters.clear()
        torch.cuda.empty_cache()


    def _ensure_base_model(self) -> None:
        if self._model is not None:
            return

        print(f"Loading base model: {self.model_id} ...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        base = WhisperForConditionalGeneration.from_pretrained(
            self.model_id,
            quantization_config=bnb_config,
            device_map="auto",
        )
        self._processor = WhisperProcessor.from_pretrained(
            self.model_id, language="english", task="transcribe"
        )
        self._model = PeftModel(base, {})
        self._model.eval()
        print("Base model ready.")

    def _switch_adapter(self, patient_id: str) -> None:
        if self._active_patient == patient_id:
            return  

        path = adapter_path(patient_id, self.ckts_dir)

        if patient_id not in self._loaded_adapters:
            print(f"Loading adapter for patient '{patient_id}' from {path} ...")
            self._model.load_adapter(path, adapter_name=patient_id)
            self._loaded_adapters.add(patient_id)
            print(f"Adapter '{patient_id}' cached.")

        self._model.set_adapter(patient_id)
        self._active_patient = patient_id

    def _to_array(self, audio_input) -> np.ndarray:
        if isinstance(audio_input, (str, os.PathLike)):
            wav, sr = torchaudio.load(str(audio_input))
            if sr != 16000:
                wav = torchaudio.transforms.Resample(sr, 16000)(wav)
            if wav.shape[0] > 1:
                wav = wav.mean(0, keepdim=True)
            return wav.squeeze().numpy()

        if isinstance(audio_input, tuple):
            array, sr = audio_input
            array = np.array(array, dtype=np.float32)
            if sr != 16000:
                wav = torch.tensor(array).unsqueeze(0)
                array = torchaudio.transforms.Resample(sr, 16000)(wav).squeeze().numpy()
            return array

        return np.array(audio_input, dtype=np.float32)

    def _run_inference(self, array: np.ndarray) -> str:
        inputs = self._processor.feature_extractor(
            array, sampling_rate=16000, return_tensors="pt"
        ).to(self._model.device)

        with torch.no_grad():
            generated = self._model.generate(inputs.input_features)

        return self._processor.tokenizer.decode(generated[0], skip_special_tokens=True)

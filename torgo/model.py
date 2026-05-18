import torch
from peft import LoraConfig, get_peft_model
from transformers import WhisperForConditionalGeneration

from .config import TrainConfig


def build_model(cfg: TrainConfig) -> WhisperForConditionalGeneration:
    model = WhisperForConditionalGeneration.from_pretrained(
        cfg.model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        target_modules=cfg.lora_target_modules,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="SEQ_2_SEQ_LM",
    )
    model = get_peft_model(model, lora_config)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens    = []
    model.config.use_cache          = False
    model.print_trainable_parameters()
    return model

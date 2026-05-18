from dataclasses import dataclass, field
from typing import List, Optional


DYSARTHRIC_SPEAKERS: List[str] = ["F01", "F03", "F04", "M01", "M02", "M03", "M04", "M05"]


@dataclass
class TrainConfig:
    model_id: str = "openai/whisper-large-v3-turbo"

    output_dir: str = "./adapters"
    hf_token: Optional[str] = None

    val_ratio: float = 0.2
    seed: int = 42
    speakers: List[str] = field(default_factory=lambda: list(DYSARTHRIC_SPEAKERS))

    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj", "k_proj", "out_proj"]
    )

    batch_size: int = 2
    grad_accum: int = 4
    lr: float = 1e-5
    warmup_steps: int = 50
    max_steps: int = 300
    eval_steps: int = 50

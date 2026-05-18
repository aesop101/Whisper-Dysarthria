import gc
import os

import torch
from datasets import Dataset
from transformers import Seq2SeqTrainingArguments, WhisperProcessor

from torgo import (
    TrainConfig,
    DataCollatorSpeechSeq2SeqWithPadding,
    build_model,
    make_compute_metrics,
    WhisperLoraTrainer,
)
from torgo.data import make_feature_datasets


def three_way_split(ds: Dataset, seed: int = 42):
    tmp  = ds.train_test_split(test_size=0.30, seed=seed)
    tail = tmp["test"].train_test_split(test_size=0.50, seed=seed)
    return tmp["train"], tail["train"], tail["test"]


def _training_args(output_dir: str, cfg: TrainConfig) -> Seq2SeqTrainingArguments:
    return Seq2SeqTrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.lr,
        warmup_steps=cfg.warmup_steps,
        max_steps=cfg.max_steps,
        gradient_checkpointing=True,
        bf16=True,
        eval_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_steps=cfg.eval_steps,
        save_total_limit=1,
        logging_steps=max(1, cfg.eval_steps // 5),
        predict_with_generate=False,
        remove_unused_columns=False,
        optim="adamw_torch",
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        report_to="none",
    )


def train_baseline(
    speaker_id: str,
    train_ds: Dataset,
    val_ds: Dataset,
    cfg: TrainConfig,
    processor: WhisperProcessor,
) -> str:
    print(f"\n[{speaker_id}] Training baseline ...")
    adapter_dir = os.path.join(cfg.output_dir, "baseline", speaker_id)
    os.makedirs(adapter_dir, exist_ok=True)

    train_data, val_data = make_feature_datasets(train_ds, val_ds, processor, speaker_id)
    model = build_model(cfg)

    trainer = WhisperLoraTrainer(
        args=_training_args(adapter_dir, cfg),
        model=model,
        train_dataset=train_data,
        eval_dataset=val_data,
        data_collator=DataCollatorSpeechSeq2SeqWithPadding(processor=processor),
        compute_metrics=make_compute_metrics(processor),
        processor=processor,
    )
    trainer.train()
    model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)

    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[{speaker_id}] Baseline adapter → {adapter_dir}")
    return adapter_dir

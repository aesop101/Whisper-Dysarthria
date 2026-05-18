import argparse
import gc
import os

import torch
from transformers import Seq2SeqTrainingArguments, WhisperProcessor

from torgo import (
    TrainConfig,
    build_model,
    DataCollatorSpeechSeq2SeqWithPadding,
    load_torgo_dysarthric,
    make_compute_metrics,
    make_feature_datasets,
    train_val_split,
    WhisperLoraTrainer,
)


def train_speaker(speaker_id: str, ds, cfg: TrainConfig, processor: WhisperProcessor) -> None:
    print(f"\n{'='*60}\n  Speaker: {speaker_id}  ({len(ds)} samples)\n{'='*60}")

    adapter_dir = os.path.join(cfg.output_dir, speaker_id)
    os.makedirs(adapter_dir, exist_ok=True)

    train_ds, val_ds = train_val_split(ds, val_ratio=cfg.val_ratio, seed=cfg.seed)
    print(f"  Train: {len(train_ds)} | Val: {len(val_ds)}")

    train_data, val_data = make_feature_datasets(train_ds, val_ds, processor, speaker_id)

    model = build_model(cfg)

    training_args = Seq2SeqTrainingArguments(
        output_dir=adapter_dir,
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

    trainer = WhisperLoraTrainer(
        args=training_args,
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
    print(f"  Adapter saved → {adapter_dir}")

    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--speaker",      type=str,   default=None)
    p.add_argument("--model_id",     type=str,   default="openai/whisper-large-v3-turbo")
    p.add_argument("--output_dir",   type=str,   default="./ckts")
    p.add_argument("--val_ratio",    type=float, default=0.2)
    p.add_argument("--lora_r",       type=int,   default=16)
    p.add_argument("--lora_alpha",   type=int,   default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--batch_size",   type=int,   default=2)
    p.add_argument("--grad_accum",   type=int,   default=4)
    p.add_argument("--lr",           type=float, default=1e-5)
    p.add_argument("--warmup_steps", type=int,   default=25)
    p.add_argument("--max_steps",    type=int,   default=100)
    p.add_argument("--eval_steps",   type=int,   default=25)
    p.add_argument("--hf_token",     type=str,   default=os.environ.get("HF_TOKEN"))
    return p.parse_args()


def main() -> None:
    args = parse_args()

    cfg = TrainConfig(
        model_id=args.model_id,
        output_dir=args.output_dir,
        hf_token=args.hf_token,
        val_ratio=args.val_ratio,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        eval_steps=args.eval_steps,
    )

    if cfg.hf_token:
        from huggingface_hub import login
        login(token=cfg.hf_token)

    speaker_datasets = load_torgo_dysarthric(hf_token=cfg.hf_token)

    processor = WhisperProcessor.from_pretrained(cfg.model_id, language="english", task="transcribe")

    targets = [args.speaker] if args.speaker else list(speaker_datasets.keys())
    for spk in targets:
        if spk not in speaker_datasets:
            print(f"Speaker {spk} not in dataset. Available: {list(speaker_datasets.keys())}")
            continue
        train_speaker(spk, speaker_datasets[spk], cfg, processor)

    print("\nDone. Adapters saved under:", cfg.output_dir)


if __name__ == "__main__":
    main()

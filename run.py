import argparse
import gc
import os
import sys

import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train patient adapters then launch inference app")

    p.add_argument("--skip_train", action="store_true", help="Skip training, go straight to app")
    p.add_argument("--skip_app",   action="store_true", help="Train only, do not launch app")

    p.add_argument("--ckts_dir",     type=str, default="./ckts",
                   help="Directory where adapters are saved/read (default: ./ckts)")
    p.add_argument("--model_id",     type=str, default="openai/whisper-large-v3-turbo")
    p.add_argument("--hf_token",     type=str, default=os.environ.get("HF_TOKEN"))

    p.add_argument("--speaker",      type=str,   default=None,
                   help="Train a single speaker (e.g. M01). Omit to train all.")
    p.add_argument("--val_ratio",    type=float, default=0.2)
    p.add_argument("--lora_r",       type=int,   default=16)
    p.add_argument("--lora_alpha",   type=int,   default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--batch_size",   type=int,   default=2)
    p.add_argument("--grad_accum",   type=int,   default=4)
    p.add_argument("--lr",           type=float, default=1e-5)
    p.add_argument("--warmup_steps", type=int,   default=50)
    p.add_argument("--max_steps",    type=int,   default=300)
    p.add_argument("--eval_steps",   type=int,   default=50)

    p.add_argument("--port",  type=int,  default=7860)
    p.add_argument("--share", action="store_true", help="Create public Gradio link")

    return p.parse_args()


def run_training(args: argparse.Namespace) -> None:
    from transformers import WhisperProcessor
    from torgo import (
        TrainConfig,
        load_torgo_dysarthric,
    )
    from train import train_speaker

    cfg = TrainConfig(
        model_id=args.model_id,
        output_dir=args.ckts_dir,         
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

    speaker_datasets = load_torgo_dysarthric(hf_token=cfg.hf_token)
    processor = WhisperProcessor.from_pretrained(
        cfg.model_id, language="english", task="transcribe"
    )

    targets = [args.speaker] if args.speaker else list(speaker_datasets.keys())
    for spk in targets:
        if spk not in speaker_datasets:
            print(f"Speaker '{spk}' not found. Available: {list(speaker_datasets.keys())}")
            continue
        train_speaker(spk, speaker_datasets[spk], cfg, processor)

    print(f"\nTraining complete. Adapters in: {args.ckts_dir}")

    del processor
    gc.collect()
    torch.cuda.empty_cache()
    print("GPU memory cleared.")



def run_app(args: argparse.Namespace) -> None:
    import app as _app

    _app.CKTS_DIR = args.ckts_dir
    _app.engine   = _app.InferenceEngine(ckts_dir=args.ckts_dir, model_id=args.model_id)

    patients = _app.list_patients(args.ckts_dir)
    if not patients:
        print(f"[warn] No adapters found in '{args.ckts_dir}'. "
              "Did training complete successfully?")
    else:
        print(f"Launching app with adapters: {patients}")

    demo = _app.build_ui()
    demo.launch(server_port=args.port, share=args.share)



def main() -> None:
    args = parse_args()

    if args.hf_token:
        from huggingface_hub import login
        login(token=args.hf_token)

    if not args.skip_train:
        run_training(args)

    if not args.skip_app:
        run_app(args)


if __name__ == "__main__":
    main()

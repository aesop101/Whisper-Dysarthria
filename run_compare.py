import argparse
import gc
import os

import torch
from transformers import WhisperProcessor

from torgo import TrainConfig, load_torgo_dysarthric
from compare import (
    three_way_split,
    train_baseline,
    evaluate_baseline,
    build_report,
    analyze_phoneme_impairment,
    print_phoneme_table,
    save_phoneme_report,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()

    p.add_argument("--speaker",       type=str, default=None,
                   help="Run for a single speaker (e.g. M01). Omit for all.")
    p.add_argument("--skip_train",    action="store_true",
                   help="Skip training; only evaluate existing adapters.")

    p.add_argument("--output_dir",    type=str, default="./compare_out",
                   help="Root dir for adapters + report (default: ./compare_out)")
    p.add_argument("--report_dir",    type=str, default=None,
                   help="Where to save report files (default: output_dir/report)")

    p.add_argument("--model_id",      type=str, default="openai/whisper-large-v3-turbo")

    p.add_argument("--val_ratio",    type=float, default=0.15)
    p.add_argument("--lora_r",       type=int,   default=16)
    p.add_argument("--lora_alpha",   type=int,   default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--batch_size",   type=int,   default=2)
    p.add_argument("--grad_accum",   type=int,   default=4)
    p.add_argument("--lr",           type=float, default=1e-5)
    p.add_argument("--warmup_steps", type=int,   default=50)
    p.add_argument("--max_steps",    type=int,   default=100)
    p.add_argument("--eval_steps",   type=int,   default=50)
    p.add_argument("--hf_token",     type=str,   default=os.environ.get("HF_TOKEN"))

    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.hf_token:
        from huggingface_hub import login
        login(token=args.hf_token)

    report_dir = args.report_dir or os.path.join(args.output_dir, "report")
    if args.speaker and not args.report_dir:
        report_dir = os.path.join(report_dir, args.speaker)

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

    speaker_datasets = load_torgo_dysarthric(hf_token=args.hf_token)
    targets = [args.speaker] if args.speaker else list(speaker_datasets.keys())

    processor = WhisperProcessor.from_pretrained(
        args.model_id, language="english", task="transcribe"
    )

    results: dict[str, dict] = {}
    phoneme_reports: dict = {}

    for spk in targets:
        if spk not in speaker_datasets:
            print(f"Speaker '{spk}' not found. Available: {list(speaker_datasets.keys())}")
            continue

        print(f"\n{'='*64}\n  Speaker: {spk}\n{'='*64}")
        train_ds, val_ds, test_ds = three_way_split(speaker_datasets[spk])
        print(f"  Train {len(train_ds)} | Val {len(val_ds)} | Test {len(test_ds)}")

        entry: dict = {"n_test": len(test_ds)}
        adapter_dir = os.path.join(args.output_dir, "baseline", spk)

        if not args.skip_train:
            _adapter_done = os.path.isfile(
                os.path.join(adapter_dir, "adapter_model.safetensors")
            )
            if _adapter_done:
                print(f"[{spk}] Adapter already exists, skipping training.")
            else:
                train_baseline(spk, train_ds, val_ds, cfg, processor)

        if os.path.isdir(adapter_dir):
            print(f"\n[{spk}] Evaluating ...")
            res = evaluate_baseline(adapter_dir, args.model_id, test_ds)
            entry["baseline_wer"] = res["wer"]
            print(f"  WER: {res['wer']:.2f}%")

            ph_report = analyze_phoneme_impairment(
                res["references"], res["predictions"], speaker_id=spk
            )
            phoneme_reports[spk] = ph_report
            print(f"  PER: {ph_report.phoneme_error_rate:.1f}% ({ph_report.severity})")
        else:
            print(f"  [skip] No adapter found at {adapter_dir}")

        results[spk] = entry

        gc.collect()
        torch.cuda.empty_cache()

    if results:
        build_report(results, report_dir)
    else:
        print("No results to report.")

    if phoneme_reports:
        print("\n--- Phoneme-level impairment ---")
        print_phoneme_table(phoneme_reports)
        save_phoneme_report(phoneme_reports, report_dir)

        for spk, r in sorted(phoneme_reports.items()):
            print(f"\n{'─'*50}\n{r.summary()}")


if __name__ == "__main__":
    main()

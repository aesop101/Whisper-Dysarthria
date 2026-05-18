# Whisper Dysarthria — Personalized ASR for Dysarthric Speech from TORGO via Speaker-Specific LoRA Adapters

Fine-tuning OpenAI's Whisper model with lightweight LoRA adapters for each dysarthric speaker in the TORGO database, and evaluating performance with phoneme-level error rate analysis and impairment pattern detection.

---

## Components

| File / Module | Description |
|---|---|
| [run.py](run.py) | Main orchestrator — trains speaker adapters then launches the Gradio web app; supports `--skip_train` and `--skip_app` flags. |
| [train.py](train.py) | Standalone training script — fine-tunes Whisper on a single dysarthric speaker using LoRA. |
| [app.py](app.py) | Gradio web interface — loads trained speaker adapters and transcribes uploaded or recorded audio. |
| [run_compare.py](run_compare.py) | Entry point for comparative evaluation — orchestrates training, WER/PER scoring, and report generation across speakers. |
| [torgo/](torgo/) | Core package — dataset loading, LoRA model construction, training loop, batch collation, metrics, and inference helpers. |
| [inference/](inference/) | Runtime inference package — multi-speaker adapter switching engine and adapter directory registry. |
| [compare/](compare/) | Evaluation package — WER/PER computation, phoneme-level impairment analysis, attention explainability, and report output. |
| [compare_out/](compare_out/) | Generated output directory — per-speaker WER and phoneme error rate results as CSV, JSON, and PNG files. |
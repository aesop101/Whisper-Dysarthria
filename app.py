import argparse
import os

import gradio as gr
import numpy as np

from inference import InferenceEngine, list_patients

engine: InferenceEngine = None
CKTS_DIR: str = "./ckts"


def get_patient_choices() -> list[str]:
    return list_patients(CKTS_DIR)


def run_transcription(patient_id: str, audio) -> tuple[str, str]:

    if not patient_id:
        return "", "Please select a patient ID."
    if audio is None:
        return "", "Please provide an audio input."

    try:
        sr, array = audio
        array = array.astype(np.float32)
        if array.dtype != np.float32 or array.max() > 1.0:
            array = array / 32768.0
        if array.ndim == 2:
            array = array.mean(axis=1)

        text = engine.transcribe(patient_id, (array, sr))
        status = f"Active adapter: {engine.active_patient} | Cached: {engine.loaded_patients}"
        return text, status

    except FileNotFoundError as e:
        return "", f"Error: {e}"
    except Exception as e:
        return "", f"Unexpected error: {e}"


def refresh_patients() -> gr.update:
    choices = get_patient_choices()
    return gr.update(choices=choices, value=choices[0] if choices else None)



def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Dysarthric ASR — Personwise Whisper") as demo:
        gr.Markdown("## Dysarthric Speech Recognition\nSelect a patient ID to load their LoRA adapter, then upload or record audio.")

        with gr.Row():
            with gr.Column(scale=1):
                patient_dd = gr.Dropdown(
                    choices=get_patient_choices(),
                    label="Patient ID",
                    info="Adapters found in ckts/",
                )
                refresh_btn = gr.Button("Refresh patient list", size="sm")

                audio_in = gr.Audio(
                    sources=["upload", "microphone"],
                    type="numpy",
                    label="Audio input",
                )
                run_btn = gr.Button("Transcribe", variant="primary")

            with gr.Column(scale=1):
                text_out  = gr.Textbox(label="Transcription", lines=4, interactive=False)
                status_out = gr.Textbox(label="Engine status", lines=2, interactive=False)

        refresh_btn.click(fn=refresh_patients, outputs=patient_dd)
        run_btn.click(
            fn=run_transcription,
            inputs=[patient_dd, audio_in],
            outputs=[text_out, status_out],
        )

    return demo



def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ckts_dir",  type=str, default="./ckts")
    p.add_argument("--model_id",  type=str, default="openai/whisper-large-v3-turbo")
    p.add_argument("--port",      type=int, default=7860)
    p.add_argument("--share",     action="store_true", help="Create public Gradio link")
    p.add_argument("--hf_token",  type=str, default=os.environ.get("HF_TOKEN"))
    return p.parse_args()


def main() -> None:
    global engine, CKTS_DIR

    args = parse_args()
    CKTS_DIR = args.ckts_dir

    if args.hf_token:
        from huggingface_hub import login
        login(token=args.hf_token)

    patients = list_patients(CKTS_DIR)
    if not patients:
        print(f"[warn] No patient adapters found in '{CKTS_DIR}'. "
              "Run train.py first, then copy adapter folders here.")
    else:
        print(f"Found adapters for: {patients}")

    engine = InferenceEngine(ckts_dir=CKTS_DIR, model_id=args.model_id)

    demo = build_ui()
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()

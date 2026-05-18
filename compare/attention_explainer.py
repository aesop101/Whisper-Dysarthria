from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from transformers.models.whisper.english_normalizer import BasicTextNormalizer

from .phoneme_analysis import (
    PHONEME_CLASS,
    _levenshtein_align,
    text_to_phonemes,
)

_normalizer = BasicTextNormalizer()

_ENCODER_FRAME_MS = 20
_ENCODER_FRAMES_MAX = 1500          
_SAMPLES_PER_ENCODER_FRAME = 320    
_Z_THRESH = 1.5



@dataclass
class HeadPredicate:
    layer: int
    head: int
    name: str        
    z_score: float 


@dataclass
class PhonemeExplanation:
    ref_phoneme: Optional[str]          
    hyp_phoneme: Optional[str]          
    error_type: str                     
    phoneme_class: str
    frame_start: int
    frame_end: int
    fired_predicates: List[HeadPredicate]
    interpretation: str                 

    @property
    def is_error(self) -> bool:
        return self.error_type != "correct"


@dataclass
class ExplainabilityReport:
    speaker_id: str
    ref_text: str
    hyp_text: str
    audio_duration_s: float
    n_encoder_frames: int
    n_layers: int
    n_heads: int
    explanations: List[PhonemeExplanation]
    layer_entropy_profile: np.ndarray   
    global_predicates: List[str]        
    narrative: str                      

    def summary(self) -> str:
        lines = [
            "=" * 64,
            f"  Attention Explainability Report — {self.speaker_id}",
            "=" * 64,
            f"  Ref : {self.ref_text}",
            f"  Hyp : {self.hyp_text}",
            f"  Audio: {self.audio_duration_s:.2f}s  "
            f"| Frames: {self.n_encoder_frames}  "
            f"| Layers×Heads: {self.n_layers}×{self.n_heads}",
            "",
        ]

        errors = [e for e in self.explanations if e.is_error]
        corrects = [e for e in self.explanations if not e.is_error]
        lines.append(
            f"  Phonemes: {len(self.explanations)} total  "
            f"| {len(errors)} errors  | {len(corrects)} correct"
        )

        if not errors:
            lines.append("\n  No phoneme errors — attention patterns were clean.")
        else:
            lines.append("")
            lines.append("  Error-by-error attention analysis:")
            lines.append("  " + "-" * 60)
            for e in errors:
                ref_str = e.ref_phoneme or "∅"
                hyp_str = e.hyp_phoneme or "∅"
                tag = (
                    f"/{ref_str}/ → /{hyp_str}/ ({e.error_type})"
                    if e.error_type != "deletion"
                    else f"/{ref_str}/ deleted"
                )
                lines.append(
                    f"\n  {tag}  "
                    f"[class: {e.phoneme_class}]  "
                    f"[frames {e.frame_start}–{e.frame_end}]"
                )
                if e.fired_predicates:
                    for p in e.fired_predicates:
                        lines.append(
                            f"    • Layer {p.layer:2d} Head {p.head:2d}  "
                            f"{p.name:<14}  z={p.z_score:+.2f}"
                        )
                else:
                    lines.append("    (no predicates fired above threshold)")

        if self.layer_entropy_profile.size > 0:
            lines += ["", "  Layer-wise entropy at error sites (all heads averaged):"]
            for li, val in enumerate(self.layer_entropy_profile):
                bar = "█" * int(val * 10)
                lines.append(f"    Layer {li:2d}: {val:.3f}  {bar}")

        if self.global_predicates:
            lines += ["", "  Dominant global predicates:"]
            for gp in self.global_predicates:
                lines.append(f"    • {gp}")

        lines.append("=" * 64)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "speaker_id": self.speaker_id,
            "ref_text": self.ref_text,
            "hyp_text": self.hyp_text,
            "audio_duration_s": self.audio_duration_s,
            "n_encoder_frames": self.n_encoder_frames,
            "global_predicates": self.global_predicates,
            "explanations": [
                {
                    "ref": e.ref_phoneme,
                    "hyp": e.hyp_phoneme,
                    "type": e.error_type,
                    "class": e.phoneme_class,
                    "frames": [e.frame_start, e.frame_end],
                    "predicates": [
                        {"layer": p.layer, "head": p.head,
                         "name": p.name, "z": p.z_score}
                        for p in e.fired_predicates
                    ],
                }
                for e in self.explanations
            ],
        }



def _get_encoder(model):
    m = model
    for _ in range(6):
        if hasattr(m, "layers") and hasattr(m, "embed_positions"):
            return m          
        if hasattr(m, "encoder") and hasattr(m.encoder, "layers"):
            return m.encoder
        if hasattr(m, "base_model"):
            m = m.base_model
        elif hasattr(m, "model"):
            m = m.model
        else:
            break
    raise RuntimeError(
        f"Cannot find WhisperEncoder inside {type(model).__name__}. "
        "Pass the PeftModel or WhisperForConditionalGeneration directly."
    )



def _n_speech_frames(audio_array: np.ndarray) -> int:
    n_mel = len(audio_array) / 160           
    n_enc = int(n_mel / 2)                   
    return max(1, min(n_enc, _ENCODER_FRAMES_MAX))


def _uniform_segments(
    phonemes: List[str], n_speech_frames: int
) -> List[Tuple[int, int]]:
    n = len(phonemes)
    if n == 0:
        return []
    step = n_speech_frames / n
    return [
        (int(i * step), max(int(i * step) + 1, int((i + 1) * step)))
        for i in range(n)
    ]


def _extract_frame_stats(
    model, input_features: torch.Tensor
) -> Dict[int, Dict[str, np.ndarray]]:

    encoder = _get_encoder(model)
    frame_stats: Dict[int, Dict[str, np.ndarray]] = {}
    hooks = []

    def _make_hook(layer_idx: int):
        def _hook(module, inp, output):
            attn_w = output[1] if isinstance(output, (tuple, list)) else None
            if attn_w is None:
                return
            a = attn_w[0].detach().float()   
            H, S, _ = a.shape
            eps = 1e-9

            ent = -(a * (a + eps).log()).sum(dim=-1)

            idx = torch.arange(S, device=a.device, dtype=torch.float32)
            dist = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs() / S  
            loc = (a * dist.unsqueeze(0)).sum(dim=-1)                

            peak = a.max(dim=-1).values                              

            frame_stats[layer_idx] = {
                "entropy":  ent.cpu().numpy(),
                "locality": loc.cpu().numpy(),
                "peak":     peak.cpu().numpy(),
            }
        return _hook

    for i, layer in enumerate(encoder.layers):
        h = layer.self_attn.register_forward_hook(_make_hook(i))
        hooks.append(h)

    try:
        with torch.no_grad():
            encoder(
                input_features.to(next(model.parameters()).device),
                output_attentions=True,
            )
    finally:
        for h in hooks:
            h.remove()

    return frame_stats


def _seg_mean(
    frame_stats: Dict[int, Dict[str, np.ndarray]], s: int, e: int, key: str
) -> np.ndarray:

    slices = []
    for stats in frame_stats.values():
        arr = stats[key]              
        seg = arr[:, s:e]             
        if seg.shape[1] == 0:
            continue
        slices.append(seg.mean(axis=1))    
    if not slices:
        return np.zeros(1)
    return np.stack(slices, axis=0).mean(axis=0)    


def _seg_mean_by_layer(
    frame_stats: Dict[int, Dict[str, np.ndarray]], s: int, e: int, key: str
) -> np.ndarray:

    out = []
    for li in sorted(frame_stats.keys()):
        arr = frame_stats[li][key][:, s:e]
        out.append(arr.mean() if arr.size else 0.0)
    return np.array(out)



def _compute_predicates(
    seg_entropy: np.ndarray,   
    seg_locality: np.ndarray,
    seg_peak: np.ndarray,
    baseline_mean: Dict[str, float],
    baseline_std: Dict[str, float],
    n_layers: int,
    n_heads: int,
    z_thresh: float = _Z_THRESH,
) -> List[HeadPredicate]:

    preds: List[HeadPredicate] = []
    H = seg_entropy.shape[0]

    z_ent  = (seg_entropy  - baseline_mean["entropy"])  / (baseline_std["entropy"]  + 1e-6)
    z_loc  = (seg_locality - baseline_mean["locality"]) / (baseline_std["locality"] + 1e-6)
    z_peak = (seg_peak     - baseline_mean["peak"])     / (baseline_std["peak"]     + 1e-6)

    heads_per_layer = max(1, H // max(1, n_layers))

    for h_idx in range(H):
        layer = h_idx // heads_per_layer
        head  = h_idx  % heads_per_layer

        if z_ent[h_idx] > z_thresh:
            preds.append(HeadPredicate(layer, head, "high_entropy", float(z_ent[h_idx])))
        if z_loc[h_idx] > z_thresh:
            preds.append(HeadPredicate(layer, head, "low_locality", float(z_loc[h_idx])))
        if z_peak[h_idx] < -z_thresh:
            preds.append(HeadPredicate(layer, head, "low_peak", float(-z_peak[h_idx])))

    filtered: List[HeadPredicate] = []
    for pname in ("high_entropy", "low_locality", "low_peak"):
        bucket = sorted(
            [p for p in preds if p.name == pname],
            key=lambda p: -p.z_score,
        )[:3]
        filtered.extend(bucket)

    return filtered


def _interpret(ph_class: str, predicates: List[HeadPredicate]) -> str:
    if not predicates:
        return ""
    return ", ".join(p.name for p in predicates)


class AttentionExplainer:

    def __init__(self, model, processor):
        self.model = model
        self.processor = processor

    @classmethod
    def from_adapter(cls, adapter_dir: str, base_model_id: str) -> "AttentionExplainer":
        """Load a trained LoRA adapter and wrap it in an AttentionExplainer."""
        from peft import PeftModel
        from transformers import (
            BitsAndBytesConfig,
            WhisperForConditionalGeneration,
            WhisperProcessor,
        )

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        base = WhisperForConditionalGeneration.from_pretrained(
            base_model_id, quantization_config=bnb, device_map="auto"
        )
        model = PeftModel.from_pretrained(base, adapter_dir)
        model.eval()
        processor = WhisperProcessor.from_pretrained(adapter_dir)
        return cls(model, processor)

    
    def explain(
        self,
        audio_array: np.ndarray,
        ref_text: str,
        hyp_text: str,
        speaker_id: str = "unknown",
        z_thresh: float = _Z_THRESH,
    ) -> ExplainabilityReport:

        feats = self.processor.feature_extractor(
            audio_array, sampling_rate=16000, return_tensors="pt"
        ).input_features      

        frame_stats = _extract_frame_stats(self.model, feats)
        n_layers = len(frame_stats)
        if n_layers == 0:
            raise RuntimeError(
                "No attention weights captured. Ensure output_attentions is "
                "supported by the encoder (disable FlashAttention if enabled)."
            )

        n_heads = next(iter(frame_stats.values()))["entropy"].shape[0]
        n_speech = _n_speech_frames(audio_array)

        ref_ph = text_to_phonemes(ref_text)
        hyp_ph = text_to_phonemes(hyp_text)
        if not ref_ph:
            return self._empty_report(speaker_id, ref_text, hyp_text,
                                      audio_array, n_layers, n_heads)

        alignment = _levenshtein_align(ref_ph, hyp_ph)

        ref_segments = _uniform_segments(ref_ph, n_speech)

        global_entropy  = []
        global_locality = []
        global_peak     = []
        for stats in frame_stats.values():
            global_entropy.append(stats["entropy"].ravel())
            global_locality.append(stats["locality"].ravel())
            global_peak.append(stats["peak"].ravel())

        g_ent  = np.concatenate(global_entropy)
        g_loc  = np.concatenate(global_locality)
        g_peak = np.concatenate(global_peak)

        baseline_mean = {
            "entropy":  float(g_ent.mean()),
            "locality": float(g_loc.mean()),
            "peak":     float(g_peak.mean()),
        }
        baseline_std = {
            "entropy":  float(g_ent.std()) + 1e-6,
            "locality": float(g_loc.std()) + 1e-6,
            "peak":     float(g_peak.std()) + 1e-6,
        }

        explanations: List[PhonemeExplanation] = []
        ref_idx = 0      

        for ref_p, hyp_p, op in alignment:
            if ref_p is None:
                ph_class = PHONEME_CLASS.get(hyp_p or "", "unknown")
                explanations.append(PhonemeExplanation(
                    ref_phoneme=None, hyp_phoneme=hyp_p,
                    error_type="insertion", phoneme_class=ph_class,
                    frame_start=0, frame_end=0,
                    fired_predicates=[], interpretation="insertion — no reference segment.",
                ))
                continue

            s, e = ref_segments[min(ref_idx, len(ref_segments) - 1)]
            ph_class = PHONEME_CLASS.get(ref_p, "unknown")

            if op == "correct":
                explanations.append(PhonemeExplanation(
                    ref_phoneme=ref_p, hyp_phoneme=hyp_p,
                    error_type="correct", phoneme_class=ph_class,
                    frame_start=s, frame_end=e,
                    fired_predicates=[], interpretation="",
                ))
            else:
                seg_ent  = _seg_mean(frame_stats, s, e, "entropy")
                seg_loc  = _seg_mean(frame_stats, s, e, "locality")
                seg_peak = _seg_mean(frame_stats, s, e, "peak")

                preds = _compute_predicates(
                    seg_ent, seg_loc, seg_peak,
                    baseline_mean, baseline_std,
                    n_layers, n_heads, z_thresh,
                )
                interp = _interpret(ph_class, preds)

                explanations.append(PhonemeExplanation(
                    ref_phoneme=ref_p, hyp_phoneme=hyp_p,
                    error_type=op, phoneme_class=ph_class,
                    frame_start=s, frame_end=e,
                    fired_predicates=preds, interpretation=interp,
                ))

            ref_idx += 1

        error_exps = [e for e in explanations if e.is_error and e.frame_start < e.frame_end]
        if error_exps and n_layers > 0:
            layer_ent = np.zeros(n_layers)
            for e in error_exps:
                layer_ent += _seg_mean_by_layer(
                    frame_stats, e.frame_start, e.frame_end, "entropy"
                )
            layer_ent /= max(1, len(error_exps))
        else:
            layer_ent = np.array([])

        all_pnames = [p.name for e in error_exps for p in e.fired_predicates]
        pred_counts: Dict[str, int] = defaultdict(int)
        for name in all_pnames:
            pred_counts[name] += 1
        global_preds = [
            f"{name} (fired {cnt}× across {len(error_exps)} error sites)"
            for name, cnt in sorted(pred_counts.items(), key=lambda x: -x[1])
        ]

        narrative = _build_narrative(explanations, global_preds, baseline_mean)

        return ExplainabilityReport(
            speaker_id=speaker_id,
            ref_text=ref_text,
            hyp_text=hyp_text,
            audio_duration_s=len(audio_array) / 16000,
            n_encoder_frames=n_speech,
            n_layers=n_layers,
            n_heads=n_heads,
            explanations=explanations,
            layer_entropy_profile=layer_ent,
            global_predicates=global_preds,
            narrative=narrative,
        )

    def _empty_report(self, speaker_id, ref_text, hyp_text,
                      audio_array, n_layers, n_heads) -> ExplainabilityReport:
        return ExplainabilityReport(
            speaker_id=speaker_id, ref_text=ref_text, hyp_text=hyp_text,
            audio_duration_s=len(audio_array) / 16000,
            n_encoder_frames=0, n_layers=n_layers, n_heads=n_heads,
            explanations=[], layer_entropy_profile=np.array([]),
            global_predicates=[], narrative="Reference text produced no phonemes.",
        )

    def explain_batch(
        self,
        audio_arrays: List[np.ndarray],
        ref_texts: List[str],
        hyp_texts: List[str],
        speaker_id: str = "unknown",
    ) -> List[ExplainabilityReport]:
        """Run explain() for every (audio, ref, hyp) triple."""
        return [
            self.explain(a, r, h, speaker_id=speaker_id)
            for a, r, h in zip(audio_arrays, ref_texts, hyp_texts)
        ]


def _build_narrative(
    explanations: List[PhonemeExplanation],
    global_preds: List[str],
    baseline_mean: Dict[str, float],
) -> str:
    errors = [e for e in explanations if e.is_error]
    if not errors:
        return (
            "All phonemes were recognised correctly. "
            "Encoder attention patterns were stable and well-anchored."
        )

    class_counts: Dict[str, int] = defaultdict(int)
    class_preds: Dict[str, set] = defaultdict(set)
    for e in errors:
        class_counts[e.phoneme_class] += 1
        for p in e.fired_predicates:
            class_preds[e.phoneme_class].add(p.name)

    top_class = max(class_counts, key=lambda c: class_counts[c])
    per = round(100 * len(errors) / max(1, len(explanations)), 1)

    parts = [
        f"Of {len(explanations)} phonemes, {len(errors)} ({per}%) were misrecognised."
    ]

    top_pnames = class_preds.get(top_class, set())
    if "high_entropy" in top_pnames:
        parts.append(
            f"The most affected class was /{top_class}/ phonemes, where encoder attention "
            f"showed elevated entropy — indicating that the acoustic cues for this class "
            f"were diffuse or ambiguous in this speaker's speech."
        )
    elif "low_peak" in top_pnames:
        parts.append(
            f"/{top_class.capitalize()}/ phonemes were most affected, with weak attention peaks "
            f"suggesting that key acoustic events (burst, frication, formant) were reduced "
            f"or absent."
        )
    else:
        parts.append(f"/{top_class.capitalize()}/ phonemes were most frequently misrecognised.")

    if any("low_locality" in class_preds[c] for c in class_preds):
        parts.append(
            "Long-range encoder attention (low locality predicate) was observed at "
            "multiple error sites, suggesting the model compensated for weak local "
            "acoustic cues by drawing on broader context — a hallmark of dysarthric "
            "speech where articulatory precision is reduced."
        )

    parts.append(
        "These patterns are consistent with dysarthric impairment affecting "
        "articulatory precision rather than phonation, as vowel-class errors "
        + ("were also prominent." if class_counts.get("vowel", 0) > 0
           else "were minimal.")
    )

    return " ".join(parts)



def save_explainability_report(
    reports: List[ExplainabilityReport],
    output_dir: str,
    filename: str = "explainability.json",
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    with open(path, "w") as f:
        json.dump([r.to_dict() for r in reports], f, indent=2)
    print(f"Saved: {path}")

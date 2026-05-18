from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from transformers.models.whisper.english_normalizer import BasicTextNormalizer

_normalizer = BasicTextNormalizer()

PHONEME_CLASS: Dict[str, str] = {
    "AA": "vowel",   "AE": "vowel",   "AH": "vowel",   "AO": "vowel",
    "AW": "vowel",   "AX": "vowel",   "AY": "vowel",   "EH": "vowel",
    "ER": "vowel",   "EY": "vowel",   "IH": "vowel",   "IX": "vowel",
    "IY": "vowel",   "OW": "vowel",   "OY": "vowel",   "UH": "vowel",
    "UW": "vowel",   "UX": "vowel",

    "B": "plosive",  "D": "plosive",  "G": "plosive",
    "P": "plosive",  "T": "plosive",  "K": "plosive",

    "DH": "fricative", "F": "fricative",  "S": "fricative",
    "SH": "fricative", "TH": "fricative", "V": "fricative",
    "Z":  "fricative", "ZH": "fricative",

    "CH": "affricate", "JH": "affricate",

    "M": "nasal",  "N": "nasal",  "NG": "nasal",

    "L": "approximant", "R": "approximant",
    "W": "approximant", "Y": "approximant",

    "HH": "glottal",
}

_VOICING_PAIRS: frozenset[frozenset] = frozenset({
    frozenset(("P", "B")),  frozenset(("T", "D")),  frozenset(("K", "G")),
    frozenset(("F", "V")),  frozenset(("S", "Z")),  frozenset(("SH", "ZH")),
    frozenset(("TH", "DH")), frozenset(("CH", "JH")),
})



@dataclass
class PhonemeError:
    position: int
    ref_phoneme: Optional[str]   
    hyp_phoneme: Optional[str]   
    error_type: str              
    ref_class: str               
    is_voicing_error: bool = False


@dataclass
class ImpairmentReport:
    speaker_id: str
    n_samples: int
    total_ref_phonemes: int
    phoneme_error_rate: float           
    substitutions: int
    deletions: int
    insertions: int
    class_error_rates: Dict[str, float] 
    top_substitutions: List[Tuple[str, str, int]]  
    voicing_error_rate: float           
    patterns: List[str]                 
    severity: str                       
    per_sample_per: List[float]         
    errors: List[PhonemeError] = field(default_factory=list)  

    def summary(self) -> str:
        lines = [
            f"Speaker        : {self.speaker_id}",
            f"Samples        : {self.n_samples}",
            f"Ref phonemes   : {self.total_ref_phonemes}",
            f"PER            : {self.phoneme_error_rate:.1f}%  [{self.severity}]",
            f"  Substitutions: {self.substitutions}",
            f"  Deletions    : {self.deletions}",
            f"  Insertions   : {self.insertions}",
            "",
            "Error rate by phoneme class:",
        ]
        for cls, rate in sorted(self.class_error_rates.items(), key=lambda x: -x[1]):
            bar = "█" * int(rate / 5)
            lines.append(f"  {cls:<14} {rate:>6.1f}%  {bar}")

        if self.top_substitutions:
            lines += ["", "Top substitution patterns (ref → hyp  ×count):"]
            for ref, hyp, cnt in self.top_substitutions[:10]:
                voicing_tag = "  [voicing]" if frozenset((ref, hyp)) in _VOICING_PAIRS else ""
                lines.append(f"  {ref:<6} → {hyp:<6}  ×{cnt}{voicing_tag}")

        if self.voicing_error_rate > 0:
            lines.append(f"\nVoicing errors : {self.voicing_error_rate:.1f}% of consonant errors")

        if self.patterns:
            lines += ["", "Detected impairment patterns:"]
            for p in self.patterns:
                lines.append(f"  • {p}")

        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "speaker_id": self.speaker_id,
            "n_samples": self.n_samples,
            "total_ref_phonemes": self.total_ref_phonemes,
            "phoneme_error_rate": self.phoneme_error_rate,
            "substitutions": self.substitutions,
            "deletions": self.deletions,
            "insertions": self.insertions,
            "class_error_rates": self.class_error_rates,
            "top_substitutions": [
                {"ref": r, "hyp": h, "count": c} for r, h, c in self.top_substitutions
            ],
            "voicing_error_rate": self.voicing_error_rate,
            "patterns": self.patterns,
            "severity": self.severity,
            "per_sample_per": self.per_sample_per,
        }



_g2p_cache = None


def _get_g2p():
    global _g2p_cache
    if _g2p_cache is None:
        try:
            from g2p_en import G2p
            _g2p_cache = G2p()
        except ImportError as exc:
            raise ImportError(
                "g2p_en is required for phoneme-level analysis. "
                "Install it with:  pip install g2p_en"
            ) from exc
    return _g2p_cache


def text_to_phonemes(text: str) -> List[str]:
    text = _normalizer(text).strip()
    if not text:
        return []
    g2p = _get_g2p()
    result = []
    for token in g2p(text):
        if token == " ":
            continue
        cleaned = re.sub(r"\d$", "", token).upper()
        if cleaned:
            result.append(cleaned)
    return result


def _levenshtein_align(
    ref: List[str], hyp: List[str]
) -> List[Tuple[Optional[str], Optional[str], str]]:
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j],        
                    dp[i][j - 1],        
                    dp[i - 1][j - 1],   
                )

    alignment: List[Tuple[Optional[str], Optional[str], str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1]:
            alignment.append((ref[i - 1], hyp[j - 1], "correct"))
            i -= 1; j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            alignment.append((ref[i - 1], hyp[j - 1], "substitution"))
            i -= 1; j -= 1
        elif j > 0 and (i == 0 or dp[i][j] == dp[i][j - 1] + 1):
            alignment.append((None, hyp[j - 1], "insertion"))
            j -= 1
        else:
            alignment.append((ref[i - 1], None, "deletion"))
            i -= 1

    alignment.reverse()
    return alignment



def _detect_patterns(
    class_error_rates: Dict[str, float],
    n_sub: int,
    n_del: int,
    n_ins: int,
    voicing_rate: float,
    per: float,
) -> List[str]:
    patterns = []
    total = n_sub + n_del + n_ins

    if class_error_rates.get("fricative", 0) >= 40:
        patterns.append(
            "Fricative distortion — sibilants (S, Z, SH) and labiodentals (F, V) imprecise"
        )
    if class_error_rates.get("plosive", 0) >= 35:
        patterns.append(
            "Plosive imprecision — reduced stop closure, spirantization, or unreleased stops"
        )
    if class_error_rates.get("vowel", 0) >= 30:
        patterns.append(
            "Vowel distortion — centralization or neutralization of vowel contrasts"
        )
    if class_error_rates.get("nasal", 0) >= 35:
        patterns.append(
            "Nasal consonant impairment — hypernasality or denasalization"
        )
    if class_error_rates.get("approximant", 0) >= 40:
        patterns.append(
            "Approximant/liquid imprecision — /r/, /l/, /w/ errors suggest tongue tip weakness"
        )
    if class_error_rates.get("affricate", 0) >= 45:
        patterns.append(
            "Affricate simplification — CH/JH reduced to stop or fricative components"
        )
    if total > 0 and n_del / total > 0.45:
        patterns.append(
            "Phoneme deletion tendency — suggests reduced articulatory precision or weak closure"
        )
    if voicing_rate >= 25:
        patterns.append(
            f"Voicing confusion — {voicing_rate:.0f}% of consonant errors are voicing swaps "
            "(e.g., P↔B, T↔D, S↔Z), suggesting laryngeal timing difficulty"
        )
    if per >= 60:
        patterns.append(
            "Severe articulatory breakdown across multiple phoneme classes"
        )
    if not patterns and per > 5:
        patterns.append(
            "Mild, diffuse impairment with no single dominant phoneme class"
        )

    return patterns



def analyze_phoneme_impairment(
    references: List[str],
    hypotheses: List[str],
    speaker_id: str = "unknown",
    include_errors: bool = False,
) -> ImpairmentReport:

    all_errors: List[PhonemeError] = []
    total_ref_ph = 0
    class_total: Dict[str, int] = defaultdict(int)
    class_err: Dict[str, int] = defaultdict(int)
    sub_counter: Counter = Counter()
    per_sample: List[float] = []
    n_cons_errors = 0
    n_voicing_errors = 0

    for ref_text, hyp_text in zip(references, hypotheses):
        ref_ph = text_to_phonemes(ref_text)
        hyp_ph = text_to_phonemes(hyp_text)
        if not ref_ph:
            continue

        alignment = _levenshtein_align(ref_ph, hyp_ph)
        sample_errs = 0

        for pos, (ref_p, hyp_p, op) in enumerate(alignment):
            key_ph = ref_p if ref_p is not None else hyp_p
            ph_class = PHONEME_CLASS.get(key_ph or "", "unknown")
            is_voicing = (
                op == "substitution"
                and ref_p is not None
                and hyp_p is not None
                and frozenset((ref_p, hyp_p)) in _VOICING_PAIRS
            )

            err = PhonemeError(
                position=pos,
                ref_phoneme=ref_p,
                hyp_phoneme=hyp_p,
                error_type=op,
                ref_class=ph_class,
                is_voicing_error=is_voicing,
            )
            all_errors.append(err)

            if ref_p is not None:
                class_total[ph_class] += 1

            if op != "correct":
                sample_errs += 1
                if ref_p is not None:
                    class_err[ph_class] += 1
                if op == "substitution" and ref_p and hyp_p:
                    sub_counter[(ref_p, hyp_p)] += 1
                if ph_class not in ("vowel", "unknown"):
                    n_cons_errors += 1
                    if is_voicing:
                        n_voicing_errors += 1

        total_ref_ph += len(ref_ph)
        per_sample.append(round(100 * sample_errs / len(ref_ph), 2))

    n_sub = sum(1 for e in all_errors if e.error_type == "substitution")
    n_del = sum(1 for e in all_errors if e.error_type == "deletion")
    n_ins = sum(1 for e in all_errors if e.error_type == "insertion")
    total_errors = n_sub + n_del + n_ins

    per = round(100 * total_errors / total_ref_ph, 2) if total_ref_ph else 0.0

    class_error_rates = {
        cls: round(100 * class_err[cls] / class_total[cls], 2)
        for cls in class_total
        if class_total[cls] > 0
    }

    voicing_rate = (
        round(100 * n_voicing_errors / n_cons_errors, 2)
        if n_cons_errors > 0 else 0.0
    )

    top_subs = [(r, h, c) for (r, h), c in sub_counter.most_common(20)]

    patterns = _detect_patterns(
        class_error_rates, n_sub, n_del, n_ins, voicing_rate, per
    )

    severity = "mild" if per < 20 else ("moderate" if per < 50 else "severe")

    return ImpairmentReport(
        speaker_id=speaker_id,
        n_samples=len(per_sample),
        total_ref_phonemes=total_ref_ph,
        phoneme_error_rate=per,
        substitutions=n_sub,
        deletions=n_del,
        insertions=n_ins,
        class_error_rates=class_error_rates,
        top_substitutions=top_subs,
        voicing_error_rate=voicing_rate,
        patterns=patterns,
        severity=severity,
        per_sample_per=per_sample,
        errors=all_errors if include_errors else [],
    )



def phoneme_confusion_matrix(
    report: ImpairmentReport,
) -> Dict[str, Dict[str, int]]:
    """
    Build a reference→hypothesis substitution count matrix.
    Returns {ref_phoneme: {hyp_phoneme: count}}.
    """
    matrix: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for ref_p, hyp_p, cnt in report.top_substitutions:
        matrix[ref_p][hyp_p] += cnt
    return {k: dict(v) for k, v in matrix.items()}



def print_phoneme_table(reports: Dict[str, ImpairmentReport]) -> None:
    """Print a compact multi-speaker PER comparison table to stdout."""
    classes = sorted({
        cls for r in reports.values() for cls in r.class_error_rates
    })
    col_w = 10
    header = f"{'Speaker':<10} {'PER':>6}  {'Sev':<8}" + "".join(
        f" {c[:8]:>8}" for c in classes
    )
    sep = "-" * len(header)
    print(f"\n{'PHONEME-LEVEL IMPAIRMENT SUMMARY':^{len(header)}}")
    print(sep)
    print(header)
    print(sep)

    for spk, r in sorted(reports.items()):
        row = (
            f"{spk:<10} {r.phoneme_error_rate:>6.1f}  {r.severity:<8}"
            + "".join(
                f" {r.class_error_rates.get(c, 0.0):>8.1f}" for c in classes
            )
        )
        print(row)

    print(sep)

    avg_per = round(
        sum(r.phoneme_error_rate for r in reports.values()) / len(reports), 1
    )
    avg_cls = {
        c: round(
            sum(r.class_error_rates.get(c, 0.0) for r in reports.values()) / len(reports), 1
        )
        for c in classes
    }
    print(
        f"{'AVERAGE':<10} {avg_per:>6.1f}  {'':8}"
        + "".join(f" {avg_cls[c]:>8.1f}" for c in classes)
    )
    print(sep)
    print("All values are error rates (%)\n")


def save_phoneme_report(
    reports: Dict[str, ImpairmentReport],
    output_dir: str,
) -> None:

    os.makedirs(output_dir, exist_ok=True)
    data = {spk: r.to_dict() for spk, r in reports.items()}


    json_path = os.path.join(output_dir, "phoneme_results.json")
    with open(json_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved: {json_path}")


    classes = sorted({cls for r in reports.values() for cls in r.class_error_rates})
    csv_path = os.path.join(output_dir, "phoneme_results.csv")
    headers = (
        ["speaker", "per", "severity", "substitutions", "deletions", "insertions",
         "voicing_error_rate", "n_samples"]
        + [f"class_{c}" for c in classes]
        + ["patterns"]
    )
    with open(csv_path, "w") as f:
        f.write(",".join(headers) + "\n")
        for spk, r in sorted(reports.items()):
            row = [
                spk,
                r.phoneme_error_rate,
                r.severity,
                r.substitutions,
                r.deletions,
                r.insertions,
                r.voicing_error_rate,
                r.n_samples,
            ] + [r.class_error_rates.get(c, 0.0) for c in classes] + [
                " | ".join(r.patterns)
            ]
            f.write(",".join(str(v) for v in row) + "\n")
    print(f"Saved: {csv_path}")

    _save_phoneme_plot(reports, output_dir)


def _save_phoneme_plot(
    reports: Dict[str, ImpairmentReport], output_dir: str
) -> None:
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not installed — skipping phoneme plot.")
        return

    speakers = sorted(reports.keys())
    classes = sorted({cls for r in reports.values() for cls in r.class_error_rates})

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    pers = [reports[s].phoneme_error_rate for s in speakers]
    colors = [
        "#2ecc71" if reports[s].severity == "mild" else
        "#f39c12" if reports[s].severity == "moderate" else
        "#e74c3c"
        for s in speakers
    ]
    axes[0].bar(speakers, pers, color=colors)
    axes[0].set_title("Phoneme Error Rate (PER) by Speaker")
    axes[0].set_ylabel("PER (%)")
    axes[0].set_xlabel("Speaker")
    from matplotlib.patches import Patch
    legend_els = [
        Patch(facecolor="#2ecc71", label="mild (<20%)"),
        Patch(facecolor="#f39c12", label="moderate (20–50%)"),
        Patch(facecolor="#e74c3c", label="severe (>50%)"),
    ]
    axes[0].legend(handles=legend_els, fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)
    for i, v in enumerate(pers):
        axes[0].text(i, v + 0.5, f"{v:.1f}", ha="center", fontsize=8)

    matrix = np.array([
        [reports[s].class_error_rates.get(c, 0.0) for c in classes]
        for s in speakers
    ])
    im = axes[1].imshow(matrix, aspect="auto", cmap="YlOrRd", vmin=0, vmax=100)
    axes[1].set_xticks(range(len(classes)))
    axes[1].set_xticklabels(classes, rotation=45, ha="right")
    axes[1].set_yticks(range(len(speakers)))
    axes[1].set_yticklabels(speakers)
    axes[1].set_title("Error Rate (%) by Phoneme Class")
    for i in range(len(speakers)):
        for j in range(len(classes)):
            val = matrix[i, j]
            axes[1].text(
                j, i, f"{val:.0f}",
                ha="center", va="center",
                fontsize=8,
                color="white" if val > 55 else "black",
            )
    fig.colorbar(im, ax=axes[1], label="Error Rate (%)")

    fig.tight_layout()
    path = os.path.join(output_dir, "phoneme_results.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")

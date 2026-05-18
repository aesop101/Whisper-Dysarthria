import json
import os
from typing import Dict


def build_report(results: Dict[str, dict], output_dir: str) -> None:
    """
    results schema:
    {
      "M01": {"baseline_wer": 45.2, "n_test": 24},
      ...
    }
    """
    os.makedirs(output_dir, exist_ok=True)
    _print_table(results)
    _save_json(results, output_dir)
    _save_csv(results, output_dir)
    _save_plot(results, output_dir)


def _print_table(results: dict) -> None:
    header = f"{'Speaker':<10} {'Baseline WER':>14} {'N Test':>8}"
    sep    = "-" * len(header)
    print(f"\n{'RESULTS':^{len(header)}}")
    print(sep)
    print(header)
    print(sep)

    wers = []
    for spk, r in sorted(results.items()):
        b = r.get("baseline_wer", float("nan"))
        n = r.get("n_test", "")
        print(f"{spk:<10} {b:>14.2f} {str(n):>8}")
        wers.append(b)

    print(sep)
    avg = _avg(wers)
    print(f"{'AVERAGE':<10} {avg:>14.2f}")
    print(sep + "\n")


def _save_json(results: dict, output_dir: str) -> None:
    path = os.path.join(output_dir, "results.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved: {path}")


def _save_csv(results: dict, output_dir: str) -> None:
    path = os.path.join(output_dir, "results.csv")
    headers = ["speaker", "baseline_wer", "n_test"]
    with open(path, "w") as f:
        f.write(",".join(headers) + "\n")
        for spk, r in sorted(results.items()):
            b = r.get("baseline_wer", float("nan"))
            n = r.get("n_test", "")
            f.write(f"{spk},{b},{n}\n")
    print(f"Saved: {path}")


def _save_plot(results: dict, output_dir: str) -> None:
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not installed — skipping plot.")
        return

    speakers = sorted(results.keys())
    baseline = [results[s].get("baseline_wer", 0) for s in speakers]

    x   = np.arange(len(speakers))
    fig, ax = plt.subplots(figsize=(max(6, len(speakers) * 1.2), 5))
    ax.bar(x, baseline, 0.5, label="Baseline WER", color="#4C72B0")
    ax.set_xlabel("Speaker")
    ax.set_ylabel("WER (%)")
    ax.set_title("Baseline Whisper LoRA — WER by Speaker")
    ax.set_xticks(x)
    ax.set_xticklabels(speakers)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    path = os.path.join(output_dir, "results.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def _avg(values: list) -> float:
    valid = [v for v in values if v == v]
    return round(sum(valid) / len(valid), 2) if valid else float("nan")

from typing import Callable

import evaluate
import numpy as np
from transformers.models.whisper.english_normalizer import BasicTextNormalizer

_wer_metric = evaluate.load("wer")
_normalizer = BasicTextNormalizer()


def make_compute_metrics(processor) -> Callable:
    def compute_metrics(pred) -> dict:
        predictions = pred.predictions
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        pred_ids = np.argmax(predictions, axis=-1)

        labels = pred.label_ids.copy()
        labels[labels == -100] = processor.tokenizer.pad_token_id

        pred_str  = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(labels,   skip_special_tokens=True)

        norm_pred  = [_normalizer(s) for s in pred_str]
        norm_label = [_normalizer(s) for s in label_str]

        filtered_preds  = [p for p, l in zip(norm_pred, norm_label) if l]
        filtered_labels = [l for l in norm_label if l]

        if not filtered_labels:
            return {"wer": 0.0}

        wer = 100 * _wer_metric.compute(predictions=filtered_preds, references=filtered_labels)
        return {"wer": round(wer, 2)}

    return compute_metrics

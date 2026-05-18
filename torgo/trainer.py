from transformers import Seq2SeqTrainer


class WhisperLoraTrainer(Seq2SeqTrainer):
    def __init__(self, *args, processor, **kwargs):
        super().__init__(*args, **kwargs)
        self._processor = processor

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels", None)

        if labels is not None:
            decoder_input_ids = labels.new_zeros(labels.shape)
            decoder_input_ids[:, 1:] = labels[:, :-1].clone()
            decoder_input_ids[:, 0]  = self._processor.tokenizer.bos_token_id
            decoder_input_ids = decoder_input_ids.masked_fill(
                decoder_input_ids == -100, self._processor.tokenizer.pad_token_id
            )

        base_model = model.model if hasattr(model, "model") else model
        input_features = inputs["input_features"].to(next(base_model.parameters()).dtype)
        outputs = base_model(
            input_features=input_features,
            decoder_input_ids=decoder_input_ids,
            labels=labels,
        )
        return (outputs.loss, outputs) if return_outputs else outputs.loss

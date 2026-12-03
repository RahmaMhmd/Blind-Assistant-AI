from pathlib import Path

MAX_TOKENS = 48


class TransformerScorer:
    """heavy imports stay inside so tests and ci do not need torch"""

    def __init__(self, model_dir: str | Path):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self._model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).eval()
        labels = self._model.config.id2label
        self.labels = [labels[index] for index in sorted(labels)]

    def __call__(self, text: str) -> list[float]:
        batch = self._tokenizer(text, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
        with self._torch.inference_mode():
            return self._model(**batch).logits[0].tolist()

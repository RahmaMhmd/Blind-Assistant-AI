from collections.abc import Sequence

from src.service.speech.transformer_scorer import MAX_TOKENS

from .intent_cv import ModelFactory
from .intent_rows import SentenceRow
from .train_utils import pick_device

DA_MODEL = "CAMeL-Lab/bert-base-arabic-camelbert-da"
MIX_MODEL = "CAMeL-Lab/bert-base-arabic-camelbert-mix"
EPOCHS = 5
BATCH_SIZE = 16
LEARNING_RATE = 3e-5
SEED = 42


def finetune(rows: Sequence[SentenceRow], labels: list[str], model_id: str = DA_MODEL):
    """never run in the ci image because it needs torch and the model download"""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(SEED)
    device = pick_device()
    index = {name: i for i, name in enumerate(labels)}
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    batch = tokenizer([r.text for r in rows], padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
    targets = torch.tensor([index[r.intent] for r in rows])
    loader = DataLoader(TensorDataset(batch["input_ids"], batch["attention_mask"], targets), batch_size=BATCH_SIZE, shuffle=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=index
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    model.train()
    for _ in range(EPOCHS):
        for ids, mask, target in loader:
            optimizer.zero_grad()
            model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=target.to(device)).loss.backward()
            optimizer.step()
    return model.eval(), tokenizer, device


def logits_function(model, tokenizer, device):
    import torch

    def logits(text: str) -> list[float]:
        batch = tokenizer(text, truncation=True, max_length=MAX_TOKENS, return_tensors="pt").to(device)
        with torch.inference_mode():
            return model(**batch).logits[0].tolist()

    return logits


def camelbert_factory(labels: list[str], model_id: str = DA_MODEL) -> ModelFactory:
    def factory(train):
        scorer = logits_function(*finetune(train, labels, model_id))
        return lambda text: (labels[max(range(len(labels)), key=scorer(text).__getitem__)], None)

    return factory

import math
from collections import Counter

from .features import grams


def softmax(logits):
    peak = max(logits)
    exps = [math.exp(value - peak) for value in logits]
    total = sum(exps)
    return [value / total for value in exps]


class Scorer:
    def __init__(self, model):
        self.model = model
        self.ids = [item["id"] for item in model["intents"]]

    def vector(self, text):
        table = self.model["grams"]
        sublinear = self.model["features"]["sublinear_tf"]
        counts = Counter(gram for gram in grams(text, self.model["features"]) if gram in table)
        weighted = {
            gram: ((1 + math.log(count)) if sublinear else count) * table[gram][0]
            for gram, count in counts.items()
        }
        norm = math.sqrt(sum(value * value for value in weighted.values()))
        return {gram: value / norm for gram, value in weighted.items()} if norm else {}

    def probabilities(self, text):
        vector = self.vector(text)
        if not vector:
            return {name: 1 / len(self.ids) for name in self.ids}
        logits = list(self.model["bias"])
        for gram, value in vector.items():
            for index, weight in enumerate(self.model["grams"][gram][1:]):
                logits[index] += value * weight
        return dict(zip(self.ids, softmax(logits)))

def grams(text, features):
    padded = features["pad"] + text + features["pad"]
    top = min(features["ngram_max"], len(padded))
    return [
        padded[start:start + size]
        for size in range(features["ngram_min"], top + 1)
        for start in range(len(padded) - size + 1)
    ]

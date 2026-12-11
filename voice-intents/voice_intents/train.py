from functools import partial

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .features import grams


def fit(train, features, params):
    vectorizer = TfidfVectorizer(
        analyzer=partial(grams, features=features),
        lowercase=False,
        sublinear_tf=features["sublinear_tf"],
    )
    matrix = vectorizer.fit_transform([item.text for item in train])
    classifier = LogisticRegression(
        C=params["C"],
        max_iter=params["max_iter"],
        class_weight=params["class_weight"],
        random_state=params["seed"],
    )
    classifier.fit(matrix, [item.intent for item in train])
    return vectorizer, classifier


def build_model(vectorizer, classifier, parts, decimals):
    by_id = {item["id"]: item for item in parts["intents"]}
    idf = vectorizer.idf_
    coef = classifier.coef_
    table = {
        gram: [round(float(idf[index]), decimals)] + [round(float(row[index]), decimals) for row in coef]
        for gram, index in vectorizer.vocabulary_.items()
    }
    return {
        "version": parts["version"],
        "normalizer": parts["normalizer"],
        "features": parts["features"],
        "intents": [by_id[name] for name in classifier.classes_],
        "slots": parts["slots"],
        "replies": parts["replies"],
        "confirm_band": parts["confirm_band"],
        "spoken_names": parts["spoken_names"],
        "bias": [round(float(value), decimals) for value in classifier.intercept_],
        "grams": table,
    }

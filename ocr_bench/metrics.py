import re
import unicodedata
from collections import Counter

TATWEEL = "ـ"
UNIFY = str.maketrans({"آ": "ا", "أ": "ا", "إ": "ا", "ٱ": "ا",
                       "ة": "ه", "ى": "ي",
                       **{chr(0x0660 + d): str(d) for d in range(10)},
                       **{chr(0x06F0 + d): str(d) for d in range(10)}})
SPACES = re.compile(r"\s+")
MARKS = re.compile(r"[^\w\s]")


def normalize(text: str) -> str:
    kept = "".join(ch for ch in unicodedata.normalize("NFKC", text or "")
                   if unicodedata.category(ch) != "Mn" and ch != TATWEEL)
    plain = MARKS.sub(" ", kept.translate(UNIFY).lower())
    return SPACES.sub(" ", plain).strip()


def distance(left: list, right: list) -> int:
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def cer(reference: str, guess: str) -> float:
    ref, hyp = list(normalize(reference)), list(normalize(guess))
    return min(1.0, distance(ref, hyp) / len(ref)) if ref else float(bool(hyp))


def wer(reference: str, guess: str) -> float:
    ref, hyp = normalize(reference).split(), normalize(guess).split()
    return min(1.0, distance(ref, hyp) / len(ref)) if ref else float(bool(hyp))


def word_scores(reference: str, guess: str) -> dict:
    """Order free word match because a photo has no single reading order"""
    ref, hyp = Counter(normalize(reference).split()), Counter(normalize(guess).split())
    hit = sum((ref & hyp).values())
    precision = hit / sum(hyp.values()) if hyp else 0.0
    recall = hit / sum(ref.values()) if ref else 0.0
    f1 = 2 * precision * recall / (precision + recall) if hit else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}

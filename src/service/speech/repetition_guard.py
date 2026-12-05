import math


def token_limit_for_audio(
    num_samples: int,
    sample_rate: int,
    tokens_per_second: float,
    min_tokens: int,
) -> int:
    seconds = max(0.0, num_samples / sample_rate)
    return max(min_tokens, math.ceil(seconds * tokens_per_second))


def trim_word_repeats(text: str, max_repeats: int) -> str:
    words = text.split()
    if not words:
        return ""
    kept: list[str] = []
    run = 0
    for word in words:
        run = run + 1 if kept and kept[-1] == word else 1
        if run > max_repeats:
            break
        kept.append(word)
    return " ".join(kept)

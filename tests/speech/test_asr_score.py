import pytest

from scripts.asr_eval.loop import NOT_RUN, OK, PARTIAL, transcribe_all
from scripts.asr_eval.score import clip_counts, paired_wer_difference, score
from src.evaluation.metrics.speech import speech_errors
from src.evaluation.normalization import get_normalizer

NORMALIZE = get_normalizer()
REFS = ["one two three four", "five six", "seven eight nine"]
HYPS = ["one x three", "five six", "seven eight nine ten"]


def counts(hyps):
    return [clip_counts(r, h, NORMALIZE) for r, h in zip(REFS, hyps)]


def test_corpus_rates_match_the_repository_metric():
    result = score(counts(HYPS), ["a", "b", "c"])
    repo = speech_errors(REFS, HYPS)

    assert result["wer"]["value"] == pytest.approx(repo["wer"])
    assert result["cer"]["value"] == pytest.approx(repo["cer"])


def test_empty_reference_is_an_error():
    with pytest.raises(ValueError):
        clip_counts("  ", "x", NORMALIZE)


def test_paired_difference_is_zero_for_identical_outputs():
    same = counts(HYPS)

    assert paired_wer_difference(same, same, ["a", "b", "c"])["value"] == 0.0


class SlowAdapter:
    def __init__(self, seconds):
        self.seconds = seconds
        self.model_seconds = 0.0

    def predict(self, path):
        import time
        time.sleep(self.seconds)
        return "x"


class Sample:
    def __init__(self, n):
        self.id, self.path, self.reference = f"s{n}", None, "x"


SAMPLES = [Sample(n) for n in range(20)]


def test_a_run_that_cannot_finish_is_refused_after_the_estimate_clips():
    outcome = transcribe_all(SlowAdapter(0.05), SAMPLES, time_box_minutes=0.001, estimate_clips=2)

    assert outcome.status == NOT_RUN and len(outcome.rows) == 2


def test_a_run_inside_the_box_finishes():
    outcome = transcribe_all(SlowAdapter(0.0), SAMPLES, time_box_minutes=1, estimate_clips=2)

    assert outcome.status == OK and len(outcome.rows) == len(SAMPLES)


def test_the_box_also_stops_a_run_that_slows_down():
    outcome = transcribe_all(SlowAdapter(0.05), SAMPLES, time_box_minutes=0.005, estimate_clips=len(SAMPLES) + 1)

    assert outcome.status == PARTIAL and 0 < len(outcome.rows) < len(SAMPLES)

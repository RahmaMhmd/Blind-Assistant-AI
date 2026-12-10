from typing import NamedTuple

from . import constants as c
from .normalizer import Normalizer
from .scorer import Scorer
from .slots import extract


class Decision(NamedTuple):
    status: str
    reason: str
    intent: str
    score: float
    margin: float
    runner_up: str
    slots: dict
    text: str


class Engine:
    def __init__(self, model):
        self.normalizer = Normalizer(model["normalizer"])
        self.scorer = Scorer(model)
        self.intents = {item["id"]: item for item in model["intents"]}
        self.slots = model["slots"]
        self.replies = model["replies"]
        self.confirm_band = model.get("confirm_band", {})
        self.spoken_names = model.get("spoken_names", {})

    def decide(self, raw):
        result = self.normalizer(raw)
        if not result.text:
            return Decision(c.REPEAT, c.EMPTY, "", 0.0, 0.0, "", {}, "")
        ranked = sorted(self.scorer.probabilities(result.text).items(), key=lambda pair: -pair[1])
        (top, score), (second, runner) = ranked[0], ranked[1]
        intent = self.intents[top]
        margin = score - runner
        slots = extract(result.text, intent["slots"], self.slots)
        status, reason = self.status_for(intent, score, margin, result.has_latin)
        return Decision(status, reason, top, score, margin, second, slots, result.text)

    def status_for(self, intent, score, margin, has_latin):
        if has_latin:
            return c.REPEAT, c.LATIN
        low_score = score < intent["min_score"]
        small_margin = margin < intent["min_margin"]
        if low_score or small_margin:
            reason = c.LOW_SCORE if low_score else c.SMALL_MARGIN
            band = self.confirm_band.get("min_score")
            if band is not None and intent["status"] != c.OUT_OF_SCOPE and score >= band:
                return c.ASK_CONFIRM, reason
            return c.REPEAT, reason
        if intent["status"] == c.OUT_OF_SCOPE:
            return c.NOT_A_COMMAND, ""
        if intent["status"] == c.NOT_AVAILABLE:
            return c.UNAVAILABLE, ""
        return (c.CONFIRM if intent["requires_confirmation"] else c.RUN), ""

    def ask_confirm_reply(self, intent_id):
        name = self.spoken_names.get(intent_id, intent_id)
        return self.confirm_band["reply_template"].format(command=name)

    def reply(self, raw):
        tokens = set(self.normalizer(raw).text.split())
        said_yes = bool(tokens & set(self.replies["yes"]))
        said_no = bool(tokens & set(self.replies["no"]))
        if said_yes == said_no:
            return None
        return "yes" if said_yes else "no"

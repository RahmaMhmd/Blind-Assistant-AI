import unittest

from voice_intents import constants as c
from voice_intents.bundle import load_context, model_parts
from voice_intents.dataset import load_pool, split
from voice_intents.engine import Engine
from voice_intents.files import settings
from voice_intents.scorer import Scorer
from voice_intents.train import build_model, fit


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = settings()
        normalizer, slots, intents = load_context()
        pool = load_pool(intents, normalizer)
        cls.train, cls.test = split(pool, cfg["split"]["test_fraction"], cfg["split"]["seed"])
        cls.vectorizer, cls.classifier = fit(cls.train, cfg["features"], cfg["model"])
        parts = model_parts(normalizer, slots, intents)
        cls.model = build_model(cls.vectorizer, cls.classifier, parts, cfg["export"]["weight_decimals"])
        cls.engine = Engine(cls.model)

    def test_split_has_no_shared_phrasing(self):
        self.assertFalse({item.text for item in self.train} & {item.text for item in self.test})

    def test_every_intent_is_in_both_splits(self):
        self.assertEqual({item.intent for item in self.train}, {item.intent for item in self.test})

    def test_scorer_matches_sklearn(self):
        scorer = Scorer(self.model)
        names = list(self.classifier.classes_)
        sample = self.test[:20]
        expected = self.classifier.predict_proba(self.vectorizer.transform([item.text for item in sample]))
        for item, row in zip(sample, expected):
            got = scorer.probabilities(item.text)
            for index, name in enumerate(names):
                self.assertAlmostEqual(got[name], row[index], places=4)

    def test_latin_is_rejected(self):
        decision = self.engine.decide("eلغی")
        self.assertEqual((decision.status, decision.reason), (c.REPEAT, c.LATIN))

    def test_empty_is_rejected(self):
        self.assertEqual(self.engine.decide(" ؟ ").reason, c.EMPTY)

    def test_garbage_is_not_executed(self):
        self.assertEqual(self.engine.decide("ظظظظ").status, c.REPEAT)

    def test_state_change_needs_confirmation(self):
        self.assertEqual(self.engine.decide("زود سرعة الكلام").status, c.CONFIRM)

    def test_later_feature_is_unavailable(self):
        self.assertEqual(self.engine.decide("اقرأ لي الورقة دي").status, c.UNAVAILABLE)

    def test_replies(self):
        self.assertEqual(self.engine.reply("أيوه"), "yes")
        self.assertEqual(self.engine.reply("لأ بلاش"), "no")
        self.assertIsNone(self.engine.reply("ممم"))

    def test_ask_confirm_band_and_exclusions(self):
        cmd_intent = self.engine.intents["pause"]
        oos_intent = self.engine.intents[c.OUT_OF_SCOPE]
        self.assertEqual(self.engine.status_for(cmd_intent, 0.30, 0.20, False), (c.ASK_CONFIRM, c.LOW_SCORE))
        self.assertEqual(self.engine.status_for(cmd_intent, 0.45, 0.05, False), (c.ASK_CONFIRM, c.SMALL_MARGIN))
        self.assertEqual(self.engine.status_for(cmd_intent, 0.20, 0.20, False), (c.REPEAT, c.LOW_SCORE))
        self.assertEqual(self.engine.status_for(cmd_intent, 0.30, 0.20, True), (c.REPEAT, c.LATIN))
        self.assertEqual(self.engine.status_for(oos_intent, 0.30, 0.20, False), (c.REPEAT, c.LOW_SCORE))
        prompt = self.engine.ask_confirm_reply("pause")
        self.assertIn(self.engine.spoken_names["pause"], prompt)
        self.assertEqual(self.engine.reply("أيوه"), "yes")
        self.assertEqual(self.engine.reply("لأ"), "no")


if __name__ == "__main__":
    unittest.main()

"""
tests/test_core.py - Quick automated checks for the non-UI logic.

Run from the project root:      python -m unittest discover -s tests -v
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402

# Use a throw-away database so tests never touch your real data.
_tmp = tempfile.mkdtemp()
config.DB_PATH = Path(_tmp) / "test.db"

from database import database as db                # noqa: E402
from utils import authentication as auth           # noqa: E402
from utils import prediction                       # noqa: E402
from utils.preprocessing import clean_text         # noqa: E402


class PasswordTests(unittest.TestCase):
    def test_hash_is_salted_and_verifiable(self):
        h1, h2 = auth.hash_password("Secret123"), auth.hash_password("Secret123")
        self.assertNotEqual(h1, h2)                      # random salt
        self.assertNotIn("Secret123", h1)                # never plain text
        self.assertTrue(auth.verify_password("Secret123", h1))
        self.assertFalse(auth.verify_password("secret123", h1))
        self.assertFalse(auth.verify_password("x", "garbage"))


class RegistrationTests(unittest.TestCase):
    def setUp(self):
        if config.DB_PATH.exists():
            config.DB_PATH.unlink()
        db.init_db()

    def test_validation_messages(self):
        errors = auth.validate_registration("A", "a!", "bad-email", "short", "different")
        self.assertGreaterEqual(len(errors), 4)

    def test_register_and_login(self):
        ok, errors = auth.register_user("Asha Rao", "asha_r", "Asha@Example.com", "Passw0rd!", "Passw0rd!")
        self.assertTrue(ok, errors)
        user, err = auth.authenticate("asha_r", "Passw0rd!")
        self.assertIsNone(err)
        self.assertEqual(user["email"], "asha@example.com")
        user, _ = auth.authenticate("ASHA@example.com", "Passw0rd!")   # email, any case
        self.assertIsNotNone(user)
        user, err = auth.authenticate("asha_r", "wrongpass1")
        self.assertIsNone(user)
        self.assertIn("Invalid", err)

    def test_duplicates_rejected(self):
        auth.register_user("A B", "dup_user", "dup@example.com", "Passw0rd!", "Passw0rd!")
        ok, _ = auth.register_user("A B", "DUP_USER", "other@example.com", "Passw0rd!", "Passw0rd!")
        self.assertFalse(ok)
        ok, _ = auth.register_user("A B", "other_user", "dup@example.com", "Passw0rd!", "Passw0rd!")
        self.assertFalse(ok)


class HistoryTests(unittest.TestCase):
    def setUp(self):
        if config.DB_PATH.exists():
            config.DB_PATH.unlink()
        db.init_db()
        auth.register_user("User One", "user_one", "one@example.com", "Passw0rd!", "Passw0rd!")
        auth.register_user("User Two", "user_two", "two@example.com", "Passw0rd!", "Passw0rd!")
        self.u1 = db.get_user_by_login("user_one")["id"]
        self.u2 = db.get_user_by_login("user_two")["id"]

    @staticmethod
    def _result(label, p=0.9):
        pos = p if label == "Positive" else 1 - p
        return {"label": label, "confidence": p, "prob_positive": pos, "prob_negative": 1 - pos}

    def test_isolation_filter_search_clear(self):
        db.add_prediction(self.u1, "I love 100% of this_thing", self._result("Positive"))
        db.add_prediction(self.u1, "This is awful", self._result("Negative"))
        db.add_prediction(self.u2, "Other user's tweet", self._result("Positive"))

        self.assertEqual(len(db.get_predictions_df(self.u1)), 2)
        self.assertEqual(len(db.get_predictions_df(self.u2)), 1)
        self.assertEqual(len(db.get_predictions_df(self.u1, sentiment="Negative")), 1)
        self.assertEqual(len(db.get_predictions_df(self.u1, search="awful")), 1)
        self.assertEqual(len(db.get_predictions_df(self.u1, search="%")), 1)    # literal %
        self.assertEqual(len(db.get_predictions_df(self.u1, search="zzz")), 0)

        self.assertEqual(db.clear_predictions(self.u1), 2)
        self.assertEqual(db.count_predictions(self.u1), 0)
        self.assertEqual(db.count_predictions(self.u2), 1)      # untouched

    def test_empty_frame_has_helper_columns(self):
        df = db.get_predictions_df(self.u1)
        self.assertTrue(df.empty)
        self.assertIn("created_local", df.columns)


class PreprocessingTests(unittest.TestCase):
    def test_letters_only_lowercase_no_stopwords(self):
        cleaned = clean_text("I LOVE this movie!!! 100% :) http://t.co/abc")
        for bad in ("i", "this", "100", ":)", "!"):
            self.assertNotIn(bad, cleaned.split())
        self.assertTrue(any(w.startswith("lov") for w in cleaned.split()))
        self.assertEqual(clean_text("123 !!! ..."), "")


@unittest.skipUnless((config.MODEL_DIR / "vectorizer.sav").exists(), "model files not present")
class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.vectorizer = prediction.load_artifacts()

    def test_positive_and_negative(self):
        pos = prediction.predict_sentiment("I absolutely love this new movie! It is amazing.", self.model, self.vectorizer)
        neg = prediction.predict_sentiment("This is the worst, I hate it, so sad and terrible", self.model, self.vectorizer)
        self.assertEqual(pos["label"], "Positive")
        self.assertEqual(neg["label"], "Negative")
        self.assertAlmostEqual(pos["prob_positive"] + pos["prob_negative"], 1.0, places=6)

    def test_bad_inputs(self):
        for bad in ("", "   ", "12345 !!!", "the is a", None, "x" * (config.MAX_TWEET_LENGTH + 1)):
            with self.assertRaises(prediction.InvalidInputError):
                prediction.predict_sentiment(bad, self.model, self.vectorizer)


if __name__ == "__main__":
    unittest.main()

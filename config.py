"""
config.py - Central configuration for TweetSense.

Every path, label, threshold and piece of static text lives here so that
the rest of the code never hard-codes values. Change things here first.
"""
import os
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "trained_model.sav"
VECTORIZER_PATH = MODEL_DIR / "vectorizer.sav"
# If you forgot to rename the downloaded file, these names are tried as well.
MODEL_FALLBACK_NAMES = ["trained_model__2_.sav", "trained_model (2).sav"]

# SQLite file. Override with the TWEETSENSE_DB_PATH environment variable if needed.
DB_PATH = Path(os.environ.get("TWEETSENSE_DB_PATH", BASE_DIR / "database" / "tweetsense.db"))

ASSETS_DIR = BASE_DIR / "assets"
CSS_PATH = ASSETS_DIR / "style.css"
LOGO_PATH = ASSETS_DIR / "logo.png"

# ----------------------------------------------------------------------------
# Branding
# ----------------------------------------------------------------------------
APP_NAME = "TweetSense"
APP_TAGLINE = "AI-Powered Twitter Sentiment Analysis"

# ----------------------------------------------------------------------------
# Model / prediction settings
# ----------------------------------------------------------------------------
# Sentiment140 was trained with 0 = Negative and 1 = Positive (4 was remapped to 1).
LABELS = {0: "Negative", 1: "Positive"}
POSITIVE = "Positive"
NEGATIVE = "Negative"

MAX_TWEET_LENGTH = 500          # characters accepted by the analyzer
UNCERTAIN_THRESHOLD = 0.60      # below this the UI shows a "close call" hint

# Accuracy values recorded during YOUR training phase (not live evaluation).
TRAIN_ACCURACY = 79.87
TEST_ACCURACY = 77.8

# ----------------------------------------------------------------------------
# Time zone used to DISPLAY timestamps (they are stored in UTC).
# ----------------------------------------------------------------------------
TIMEZONE = "Asia/Kolkata"

# ----------------------------------------------------------------------------
# Authentication settings (student-project level)
# ----------------------------------------------------------------------------
PBKDF2_ITERATIONS = 200_000
MIN_PASSWORD_LENGTH = 8
USERNAME_MIN = 3
USERNAME_MAX = 20

# ----------------------------------------------------------------------------
# Navigation (sidebar). The strings double as keys in app.py's router.
# ----------------------------------------------------------------------------
PAGE_DASHBOARD = "🏠  Dashboard"
PAGE_ANALYZER = "🔍  Sentiment Analyzer"
PAGE_HISTORY = "🕘  Prediction History"
PAGE_ANALYTICS = "📊  Analytics & Insights"
PAGE_ABOUT = "ℹ️  About Project"
PAGES = [PAGE_DASHBOARD, PAGE_ANALYZER, PAGE_HISTORY, PAGE_ANALYTICS, PAGE_ABOUT]

# ----------------------------------------------------------------------------
# Example tweets shown on the analyzer page: (button label, tweet text)
# ----------------------------------------------------------------------------
EXAMPLE_TWEETS = [
    ("😍 Movie love", "I absolutely love this new movie! It is amazing."),
    ("😡 Bad service", "Worst customer service ever. I waited two hours and nobody helped me. So disappointed!"),
    ("🎉 Good news", "Just got my dream job offer! Best day of my life, so happy right now :)"),
    ("😞 Rough day", "I feel terrible today. Everything is going wrong and I just want to go home."),
]

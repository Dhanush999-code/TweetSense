"""
utils/preprocessing.py - Text cleaning that mirrors the TRAINING pipeline.

The saved TF-IDF vectorizer was fitted on text that went through exactly
these steps (verified by inspecting the vectorizer's vocabulary: it contains
only lowercase letters, no digits/symbols, no stopwords, and stemmed words):

    1. Keep letters only           re.sub('[^a-zA-Z]', ' ', text)
    2. Lowercase
    3. Split into words
    4. Remove English stopwords    (NLTK stopword list)
    5. Porter-stem every remaining word
    6. Join the words back with single spaces

DO NOT add extra steps (URL removal, emoji handling, lemmatization, ...).
Any change here changes what the model sees and can silently hurt accuracy.
If your notebook did something different, edit ONLY `clean_text()` below.
"""
import re
from functools import lru_cache

# Fallback copy of NLTK's English stopword list. It is only used when the NLTK
# data cannot be downloaded (e.g. no internet). It matches NLTK's list, so
# results are identical either way.
_FALLBACK_STOPWORDS = frozenset("""
i me my myself we our ours ourselves you you're you've you'll you'd your yours
yourself yourselves he him his himself she she's her hers herself it it's its
itself they them their theirs themselves what which who whom this that that'll
these those am is are was were be been being have has had having do does did
doing a an the and but if or because as until while of at by for with about
against between into through during before after above below to from up down
in out on off over under again further then once here there when where why how
all any both each few more most other some such no nor not only own same so
than too very s t can will just don don't should should've now d ll m o re ve y
ain aren aren't couldn couldn't didn didn't doesn doesn't hadn hadn't hasn
hasn't haven haven't isn isn't ma mightn mightn't mustn mustn't needn needn't
shan shan't shouldn shouldn't wasn wasn't weren weren't won won't wouldn
wouldn't
""".split())


@lru_cache(maxsize=1)
def get_stopwords():
    """Return the English stopword set, downloading the NLTK data if needed."""
    try:
        import nltk
        from nltk.corpus import stopwords

        try:
            return frozenset(stopwords.words("english"))
        except LookupError:
            nltk.download("stopwords", quiet=True)  # one-time download
            return frozenset(stopwords.words("english"))
    except Exception:
        # No NLTK data and no internet -> use the built-in copy.
        return _FALLBACK_STOPWORDS


@lru_cache(maxsize=1)
def get_stemmer():
    """Return a single PorterStemmer instance (needs no extra NLTK data)."""
    from nltk.stem.porter import PorterStemmer
    return PorterStemmer()


@lru_cache(maxsize=100_000)
def _stem_word(word):
    """Stem one word; cached because tweets repeat the same words a lot."""
    return get_stemmer().stem(word)


def clean_text(text):
    """
    Convert a raw tweet into the exact form the TF-IDF vectorizer expects.

    Example:  "I absolutely LOVE this movie!!"  ->  "absolut love movi"
    """
    letters_only = re.sub("[^a-zA-Z]", " ", str(text))   # step 1
    words = letters_only.lower().split()                  # steps 2-3
    stop = get_stopwords()
    stemmed = [_stem_word(w) for w in words if w not in stop]  # steps 4-5
    return " ".join(stemmed)                              # step 6

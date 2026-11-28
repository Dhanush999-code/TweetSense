# 💬 TweetSense – AI-Powered Twitter Sentiment Analysis

A modern Streamlit web app that classifies tweets as **Positive** or **Negative** using a
Logistic Regression model trained on the **Sentiment140** dataset (1.6 M tweets).
Includes user accounts, prediction history, interactive Plotly analytics and a polished dark UI.

> Model performance recorded during training: **79.87 % training accuracy**, **≈ 77.8 % testing accuracy**.
> These are offline results from model development, not live evaluation of the app.

---

## ✨ Features
- 🔐 Register / login / logout (PBKDF2-SHA256 salted password hashes in SQLite)
- 🏠 Dashboard with metric cards, distribution donut and recent predictions
- 🔍 Sentiment analyzer with character counter, example tweets, probability bars
- 🕘 History: search, filter, CSV export, clear with confirmation (per-user only)
- 📊 Analytics: donut, bar, predictions over time, daily trend, recent P(Positive)
- ℹ️ About page explaining the NLP pipeline

## 📁 Project structure
```
TweetSense/
├── app.py                  # entry point: auth gate, sidebar, routing
├── config.py               # all paths, labels, thresholds
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/config.toml  # dark theme
├── models/
│   ├── trained_model.sav   # YOUR Logistic Regression model
│   └── vectorizer.sav      # YOUR fitted TF-IDF vectorizer
├── database/
│   └── database.py         # SQLite: users + predictions
├── utils/
│   ├── preprocessing.py    # training-compatible text cleaning
│   ├── authentication.py   # hashing, validation, session helpers
│   ├── prediction.py       # cached model loading + predict_sentiment()
│   ├── charts.py           # Plotly figures
│   └── ui.py               # HTML/CSS helpers
├── views/                  # one module per page (NOT named "pages" on purpose,
│   ├── login.py            #  Streamlit would auto-create a second navigation)
│   ├── dashboard.py
│   ├── analyzer.py
│   ├── history.py
│   ├── analytics.py
│   └── about.py
├── assets/
│   ├── style.css
│   └── logo.png
└── tests/test_core.py
```

## 📌 Where to put your model files
Place them in the `models/` folder with **exactly** these names:
```
models/trained_model.sav
models/vectorizer.sav
```
If your file is called `trained_model__2_.sav` (browser duplicate suffix), rename it – the app also
accepts that name as a fallback.

## 🧪 Preprocessing (verified against your vectorizer)
`utils/preprocessing.py` reproduces the training pipeline:
1. `re.sub('[^a-zA-Z]', ' ', text)` → 2. lowercase → 3. split → 4. drop NLTK English stopwords →
5. Porter-stem → 6. join with spaces.

This was inferred by inspecting your saved vectorizer (vocabulary has only lowercase letters, stemmed
words, and almost no stopwords). If your notebook differed, edit **only** `clean_text()`.

## 🚀 Run locally
```bash
# 1. Open a terminal in the TweetSense folder
cd TweetSense

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate            # Windows
source venv/bin/activate         # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) download NLTK stopwords – the app also does this automatically
python -c "import nltk; nltk.download('stopwords')"

# 5. Start the app
streamlit run app.py
```
Open http://localhost:8501.

Run the automated tests: `python -m unittest discover -s tests -v`

## ✅ How to test everything
1. **Registration** – *Create account* tab: try a short password / mismatched passwords (errors appear),
   then register with e.g. `demo_user`, `demo@example.com`, `Demo1234`.
2. **Login** – switch to *Login*, sign in with username **or** email. Wrong password → error message.
3. **Access control** – click *Logout*, refresh: you must see the login page, never the dashboard.
4. **Prediction** – *Sentiment Analyzer* → click an example or type
   `I absolutely love this new movie! It is amazing.` → **Positive**. Try `Worst service ever, so disappointed` → **Negative**.
   Try empty text or `12345 !!!` → friendly warning.
5. **History** – open *Prediction History*; search a word, filter by sentiment, download CSV, test *Danger zone → Clear*.
6. **Isolation** – register a second user; they must see an empty history.
7. **Analytics** – make several predictions; charts update from real data.

## ☁️ Deploy on Streamlit Community Cloud
**1. Upload to GitHub**
```bash
git init
git add .
git commit -m "TweetSense: initial commit"
git branch -M main
git remote add origin https://github.com/<your-username>/TweetSense.git
git push -u origin main
```
The model files are ≈ 15 MB total, well under GitHub's 100 MB per-file limit, so commit them normally
(`database/*.db` is git-ignored so no user data is uploaded).

**2. Deploy**
1. Go to https://share.streamlit.io and sign in with GitHub.
2. *Create app* → pick your repo, branch `main`, main file `app.py`.
3. (Advanced settings) choose Python 3.11 or 3.12.
4. Click *Deploy*.

**Secrets / configuration:** none are required. Optional environment variable: `TWEETSENSE_DB_PATH`.

## ⚠️ Deployment limitations
- **SQLite is not persistent on Streamlit Community Cloud.** The container filesystem is ephemeral:
  accounts and history can be wiped when the app restarts, sleeps or redeploys. Fine for demos.
  For permanent storage, switch the `database/database.py` functions to a hosted database
  (e.g. Supabase / Neon PostgreSQL) or deploy on a VM/Docker with a mounted volume.
- Sessions live in Streamlit session state: refreshing the browser tab logs the user out.
- Keep `scikit-learn==1.6.1` – a different version may fail to load or change results.
- Authentication is student-project grade (no email verification, password reset or rate limiting).

## 🛠️ Troubleshooting
| Problem | Fix |
|---|---|
| "Model files could not be loaded" | Check names/location in `models/`; reinstall `scikit-learn==1.6.1` |
| `InconsistentVersionWarning` | scikit-learn differs from 1.6.1 – reinstall from `requirements.txt` |
| NLTK download fails | App falls back to a built-in identical stopword list |
| Wrong timestamps | Change `TIMEZONE` in `config.py` |

## 🎤 Interview talking points
- Why pickled-model version pinning matters; why preprocessing must match training.
- Difference between **model confidence** and **accuracy**; limitations (sarcasm, no neutral class, noisy emoticon labels).
- Cached model loading (`st.cache_resource`), per-user data isolation, salted password hashing, HTML-escaping of user text.

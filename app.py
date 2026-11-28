"""
app.py - TweetSense entry point.

Run with:   streamlit run app.py

Responsibilities:
    * page configuration + CSS
    * database initialisation
    * authentication gate (nobody sees a page without logging in)
    * sidebar navigation and routing to the page modules in views/
"""
import streamlit as st

import config

# set_page_config must be the FIRST Streamlit command.
try:
    from PIL import Image
    _icon = Image.open(config.LOGO_PATH)
except Exception:
    _icon = "💬"

st.set_page_config(
    page_title=f"{config.APP_NAME} - {config.APP_TAGLINE}",
    page_icon=_icon,
    layout="wide",
    initial_sidebar_state="expanded",
)

from database import database as db          # noqa: E402  (after set_page_config)
from utils import authentication as auth     # noqa: E402
from utils import prediction                 # noqa: E402
from utils.ui import brand_html, esc, inject_css, render   # noqa: E402
from views import about, analytics, analyzer, dashboard, history, login   # noqa: E402


def render_sidebar(user):
    """Logo, navigation, user card and logout button."""
    with st.sidebar:
        render(brand_html(42))
        st.radio("Navigation", config.PAGES, key="current_page", label_visibility="collapsed")

        initial = (user["full_name"][:1] or user["username"][:1]).upper()
        render(
            f"""
            <div class="ts-user">
                <div class="ts-avatar">{esc(initial)}</div>
                <div>
                    <div class="ts-user-name">{esc(user['full_name'])}</div>
                    <div class="ts-user-sub">@{esc(user['username'])}</div>
                </div>
            </div>
            """
        )
        if st.button("🚪  Logout", key="logout_btn"):
            auth.logout_user()
            st.rerun()


def show_model_error(error):
    """Friendly full-page message when the .sav files are missing/broken."""
    st.error(f"**Model files could not be loaded.**\n\n{error}")
    st.markdown(
        "Place your two files in the `models/` folder with these exact names:\n\n"
        "- `models/trained_model.sav`\n- `models/vectorizer.sav`\n\n"
        "Also make sure `scikit-learn==1.6.1` is installed (the version used for training), "
        "then restart the app."
    )


def main():
    inject_css()
    db.init_db()                                   # creates tables on first run

    # ---- Authentication gate ----
    if not auth.is_authenticated():
        login.render_page()
        return

    user = auth.current_user()
    st.session_state.setdefault("current_page", config.PAGE_DASHBOARD)
    render_sidebar(user)

    # ---- Load the ML artifacts once (cached across reruns and users) ----
    model = vectorizer = None
    try:
        model, vectorizer = prediction.load_artifacts()
    except prediction.ModelLoadError as error:
        model_error = error
    else:
        model_error = None

    page = st.session_state["current_page"]

    # ---- Router ----
    if page == config.PAGE_ANALYZER:
        if model_error:
            show_model_error(model_error)
        else:
            analyzer.render_page(model, vectorizer, user)
    elif page == config.PAGE_HISTORY:
        history.render_page(user)
    elif page == config.PAGE_ANALYTICS:
        analytics.render_page(user)
    elif page == config.PAGE_ABOUT:
        about.render_page(vectorizer)
    else:
        dashboard.render_page(user)


main()

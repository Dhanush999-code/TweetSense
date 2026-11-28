"""views/login.py - Login and registration page (shown when not authenticated)."""
import streamlit as st

import config
from utils import authentication as auth
from utils.ui import esc, logo_html, render


def render_page():
    # Hide the sidebar completely on the login screen.
    st.markdown(
        "<style>[data-testid='stSidebar'], [data-testid='stSidebarCollapsedControl']"
        "{display:none !important;}</style>",
        unsafe_allow_html=True,
    )

    _, middle, _ = st.columns([1, 1.5, 1])
    with middle:
        render(
            f"""
            <div class="ts-login-hero">
                {logo_html(68)}
                <h1><span class="ts-grad-text">{config.APP_NAME}</span></h1>
                <p>{config.APP_TAGLINE}</p>
            </div>
            """
        )

        tab_login, tab_register = st.tabs(["🔐  Login", "✨  Create account"])

        # ---------------- Login ----------------
        with tab_login:
            with st.form("login_form"):
                identifier = st.text_input("Email or username", placeholder="you@example.com or username")
                password = st.text_input("Password", type="password", placeholder="Your password")
                submitted = st.form_submit_button("Login", type="primary")

            if submitted:
                user, error = auth.authenticate(identifier, password)
                if error:
                    st.error(error)
                else:
                    auth.login_user(user)
                    st.rerun()   # reruns app.py, which now shows the dashboard

        # ---------------- Registration ----------------
        with tab_register:
            with st.form("register_form"):
                full_name = st.text_input("Full name", placeholder="Your name")
                username = st.text_input("Username", placeholder="letters, numbers, underscores")
                email = st.text_input("Email", placeholder="you@example.com")
                password = st.text_input("Password", type="password", key="reg_password",
                                         placeholder=f"At least {config.MIN_PASSWORD_LENGTH} characters, letters + numbers")
                confirm = st.text_input("Confirm password", type="password", key="reg_confirm",
                                        placeholder="Repeat your password")
                created = st.form_submit_button("Create account", type="primary")

            if created:
                ok, errors = auth.register_user(full_name, username, email, password, confirm)
                if ok:
                    st.success("🎉 Account created! Switch to the **Login** tab and sign in.")
                else:
                    for message in errors:
                        st.error(message)

        render('<p class="ts-note" style="text-align:center">Student project · passwords are stored as salted hashes.</p>')

"""
utils/authentication.py - Registration, login and session handling.

Passwords are NEVER stored in plain text. We use PBKDF2-HMAC-SHA256 from
Python's standard library with a random salt per user. The stored string is:

    pbkdf2_sha256$<iterations>$<salt_hex>$<hash_hex>

This is a student-project authentication system (no email verification,
password reset, rate limiting, etc.). Do not treat it as enterprise-grade.
"""
import hashlib
import hmac
import re
import secrets
import sqlite3

import streamlit as st

import config
from database import database as db

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_USERNAME_RE = re.compile(r"^[A-Za-z0-9_]+$")


# ----------------------------------------------------------------------------
# Password hashing
# ----------------------------------------------------------------------------
def hash_password(password, iterations=None):
    iterations = iterations or config.PBKDF2_ITERATIONS
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password, stored_hash):
    """Constant-time comparison of a password against a stored hash."""
    try:
        scheme, iterations, salt_hex, hash_hex = stored_hash.split("$")
        if scheme != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iterations)
        )
        return hmac.compare_digest(digest.hex(), hash_hex)
    except (ValueError, AttributeError):
        return False


# ----------------------------------------------------------------------------
# Validation + registration
# ----------------------------------------------------------------------------
def validate_registration(full_name, username, email, password, confirm_password):
    """Return a list of human-readable error messages (empty list = valid)."""
    errors = []
    full_name, username, email = full_name.strip(), username.strip(), email.strip()

    if len(full_name) < 2:
        errors.append("Please enter your full name.")

    if not (config.USERNAME_MIN <= len(username) <= config.USERNAME_MAX):
        errors.append(
            f"Username must be {config.USERNAME_MIN}-{config.USERNAME_MAX} characters long."
        )
    elif not _USERNAME_RE.match(username):
        errors.append("Username can contain only letters, numbers and underscores.")

    if not _EMAIL_RE.match(email):
        errors.append("Please enter a valid email address.")

    if len(password) < config.MIN_PASSWORD_LENGTH:
        errors.append(f"Password must be at least {config.MIN_PASSWORD_LENGTH} characters long.")
    elif not (re.search(r"[A-Za-z]", password) and re.search(r"\d", password)):
        errors.append("Password must contain at least one letter and one number.")

    if password != confirm_password:
        errors.append("Passwords do not match.")

    return errors


def register_user(full_name, username, email, password, confirm_password):
    """Validate and create an account. Returns (success: bool, errors: list[str])."""
    errors = validate_registration(full_name, username, email, password, confirm_password)
    if errors:
        return False, errors

    username, email, full_name = username.strip(), email.strip().lower(), full_name.strip()

    if db.username_exists(username):
        return False, ["That username is already taken."]
    if db.email_exists(email):
        return False, ["An account with this email already exists."]

    try:
        db.create_user(username, email, full_name, hash_password(password))
    except sqlite3.IntegrityError:   # race condition safety net
        return False, ["That username or email is already registered."]
    return True, []


def authenticate(identifier, password):
    """
    Check credentials. Returns (user_dict | None, error_message | None).
    The same vague error is used for unknown user and wrong password on purpose.
    """
    identifier = identifier.strip()
    if not identifier or not password:
        return None, "Please enter your username/email and password."

    user = db.get_user_by_login(identifier)
    if user is None or not verify_password(password, user["password_hash"]):
        return None, "Invalid username/email or password."
    return user, None


# ----------------------------------------------------------------------------
# Session helpers (Streamlit session state)
# ----------------------------------------------------------------------------
def login_user(user):
    """Store the logged-in user in session state (never the password hash)."""
    st.session_state["authenticated"] = True
    st.session_state["user"] = {
        "id": user["id"],
        "username": user["username"],
        "email": user["email"],
        "full_name": user["full_name"],
    }
    st.session_state["current_page"] = config.PAGE_DASHBOARD


def logout_user():
    """Wipe the whole session so nothing from this user leaks to the next."""
    for key in list(st.session_state.keys()):
        del st.session_state[key]


def is_authenticated():
    return bool(st.session_state.get("authenticated")) and "user" in st.session_state


def current_user():
    return st.session_state.get("user")

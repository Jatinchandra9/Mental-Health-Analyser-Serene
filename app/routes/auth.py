"""Authentication, session expiration, Remember Me, and account settings routes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from functools import wraps
from urllib.parse import urlsplit

from flask import (
    Blueprint,
    current_app,
    flash,
    g,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

from app.database import (
    create_user,
    delete_user_account,
    get_user_by_email,
    get_user_by_id,
    get_user_data_summary,
    get_user_memory,
    get_user_preferences,
    get_user_with_password,
    list_mood_logs,
    save_user_memory,
    save_user_preferences,
    update_user_password,
    update_user_profile,
)

from app.security import rate_limiter, validate_llm_endpoint

auth_bp = Blueprint("auth", __name__)

COMMON_PASSWORDS = {
    "123456", "1234567", "12345678", "123456789", "1234567890",
    "password", "password1", "password123", "qwerty", "qwerty123",
    "admin123", "letmein", "welcome", "iloveyou", "abc12345",
}


def _validate_password_strength(password: str) -> str | None:
    if len(password) < 8:
        return "Password must be at least 8 characters long."
    if password.lower() in COMMON_PASSWORDS:
        return "That password is too common. Please choose a stronger password."
    if not any(ch.isalpha() for ch in password) or not any(ch.isdigit() for ch in password):
        return "Password must include at least one letter and one number."
    return None


def _is_safe_redirect(target: str | None) -> bool:
    if not target:
        return False
    if "\\" in target or target.startswith("//") or any(ord(c) < 32 for c in target):
        return False
    parts = urlsplit(target)
    return not parts.scheme and not parts.netloc and target.startswith("/")


def login_required(view):
    """Redirect unauthenticated visitors to the login page."""

    @wraps(view)
    def wrapped(*args, **kwargs):
        if g.user is None:
            flash("Please sign in to continue.", "info")
            return redirect(url_for("auth.login", next=request.path))
        return view(*args, **kwargs)

    return wrapped


@auth_bp.before_app_request
def load_logged_in_user() -> None:
    """Attach g.user and enforce session idle expiration when Remember Me is off."""
    g.user = None
    g.user_preferences = None

    user_id = session.get("user_id")
    if user_id is None:
        return

    now = datetime.now(timezone.utc)
    if not session.get("remember_me"):
        last_raw = session.get("last_activity")
        idle_limit = timedelta(minutes=current_app.config.get("SESSION_IDLE_MINUTES", 60))
        if last_raw:
            try:
                last_seen = datetime.fromisoformat(last_raw)
                if now - last_seen > idle_limit:
                    session.clear()
                    flash("Your session expired due to inactivity. Please sign in again.", "info")
                    return
            except ValueError:
                session.clear()
                return

    user = get_user_by_id(user_id)
    if user is None:
        session.clear()
        return

    session["last_activity"] = now.isoformat()
    g.user = user
    g.user_preferences = get_user_preferences(user["id"])


@auth_bp.route("/signup", methods=["GET", "POST"])
def signup():
    """Create a new user account and start an isolated authenticated session."""
    if g.user is not None:
        return redirect(url_for("main.chat"))

    next_url = request.args.get("next") or request.form.get("next")

    if request.method == "POST":
        if current_app.config.get("RATE_LIMIT_ENABLED", True):
            allowed, retry_after = rate_limiter.check(f"signup:{request.remote_addr}", 10, 600)
            if not allowed:
                flash("Too many signup attempts. Please wait a moment and try again.", "error")
                resp = render_template("auth/signup.html", form_data={}, next_url=next_url)
                return resp, 429, {"Retry-After": str(retry_after)}

        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")
        remember = request.form.get("remember_me") in ("1", "on", "true")

        error = None
        if not name or not email or not password:
            error = "Please fill in your name, email, and password."
        elif "@" not in email or "." not in email.split("@")[-1]:
            error = "Please enter a valid email address."
        elif (pw_err := _validate_password_strength(password)) is not None:
            error = pw_err
        elif password != confirm:
            error = "Passwords do not match."

        if error is None:
            user = create_user(name, email, generate_password_hash(password))
            if user is None:
                error = "An account with that email already exists."
            else:
                session.clear()
                session["user_id"] = user["id"]
                session["remember_me"] = remember
                session["last_activity"] = datetime.now(timezone.utc).isoformat()
                session.permanent = remember
                flash(f"Welcome, {user['name']}! Your account is ready.", "success")
                if _is_safe_redirect(next_url):
                    return redirect(next_url)
                return redirect(url_for("main.chat"))

        flash(error, "error")
        return render_template("auth/signup.html", form_data={"name": name, "email": email}, next_url=next_url), 400

    return render_template("auth/signup.html", form_data={}, next_url=next_url)


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    """Authenticate an existing user with optional Remember Me persistence."""
    if g.user is not None:
        return redirect(url_for("main.chat"))

    next_url = request.args.get("next") or request.form.get("next")

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        remember = request.form.get("remember_me") in ("1", "on", "true")

        if current_app.config.get("RATE_LIMIT_ENABLED", True):
            ip_ok, ip_retry = rate_limiter.check(f"login_ip:{request.remote_addr}", 10, 300)
            acct_ok, acct_retry = rate_limiter.check(f"login_acct:{email or 'empty'}", 10, 300)
            if not ip_ok or not acct_ok:
                retry = max(ip_retry, acct_retry)
                flash("Too many login attempts. Please wait before trying again.", "error")
                return (
                    render_template("auth/login.html", form_data={"email": email}, next_url=next_url),
                    429,
                    {"Retry-After": str(retry)},
                )

        error = None
        user = get_user_by_email(email) if email else None
        if not email or not password:
            error = "Please enter both your email and password."
        elif user is None or not check_password_hash(user["password_hash"], password):
            error = "Invalid email or password."

        if error is None:
            session.clear()
            session["user_id"] = user["id"]
            session["remember_me"] = remember
            session["last_activity"] = datetime.now(timezone.utc).isoformat()
            session.permanent = remember
            flash(f"Welcome back, {user['name']}!", "success")
            if _is_safe_redirect(next_url):
                return redirect(next_url)
            return redirect(url_for("main.chat"))

        flash(error, "error")
        return (
            render_template(
                "auth/login.html",
                form_data={"email": email, "remember_me": remember},
                next_url=next_url,
            ),
            400,
        )

    return render_template("auth/login.html", form_data={}, next_url=next_url)


@auth_bp.route("/logout", methods=["POST"])
def logout():
    """Sign out and clear the session."""
    session.clear()
    flash("You have been signed out.", "info")
    return redirect(url_for("auth.login"))


@auth_bp.route("/account", methods=["GET", "POST"])
@login_required
def account():
    """Account settings: profile, password, preferences, AI memory, mood log, delete account."""
    user_id = g.user["id"]

    if request.method == "POST":
        action = request.form.get("action", "")

        if action == "update_profile":
            name = request.form.get("name", "").strip()
            email = request.form.get("email", "").strip().lower()
            if not name or not email:
                flash("Name and email cannot be empty.", "error")
            elif "@" not in email or "." not in email.split("@")[-1]:
                flash("Please enter a valid email address.", "error")
            else:
                updated = update_user_profile(user_id, name, email)
                if updated is None:
                    flash("That email address is already in use.", "error")
                else:
                    g.user = updated
                    flash("Profile updated successfully.", "success")

        elif action == "change_password":
            current_pw = request.form.get("current_password", "")
            new_pw = request.form.get("new_password", "")
            confirm_pw = request.form.get("confirm_password", "")
            auth_user = get_user_with_password(user_id)
            if not auth_user or not check_password_hash(auth_user["password_hash"], current_pw):
                flash("Current password is incorrect.", "error")
            elif (pw_err := _validate_password_strength(new_pw)) is not None:
                flash(pw_err, "error")
            elif new_pw != confirm_pw:
                flash("New passwords do not match.", "error")
            else:
                update_user_password(user_id, generate_password_hash(new_pw))
                flash("Password updated successfully.", "success")

        elif action == "update_preferences":
            ai_personality = request.form.get("ai_personality", "empathetic")
            theme = request.form.get("theme", "light")
            model = request.form.get("model", "rf")
            show_ml_badges = request.form.get("show_ml_badges") in ("1", "on", "true")
            llm_endpoint = request.form.get("llm_endpoint", "").strip()
            llm_model = request.form.get("llm_model", "").strip()
            if llm_endpoint:
                ok_url, url_err = validate_llm_endpoint(llm_endpoint)
                if not ok_url:
                    flash(url_err, "error")
                    return redirect(url_for("auth.account"))
            save_user_preferences(
                user_id,
                ai_personality=ai_personality,
                theme=theme,
                settings={
                    "model": model if model in ("rf", "lr") else "rf",
                    "show_ml_badges": show_ml_badges,
                    "llm_endpoint": llm_endpoint,
                    "llm_model": llm_model,
                },
            )
            flash("Preferences saved to your account.", "success")

        elif action == "update_memory":
            memory_summary = request.form.get("memory_summary", "")
            save_user_memory(user_id, memory_summary)
            flash("AI memory summary updated.", "success")

        elif action == "delete_account":
            confirm_password = request.form.get("delete_password", "")
            confirm_check = request.form.get("confirm_delete") in ("1", "on", "true")
            auth_user = get_user_with_password(user_id)
            if not confirm_check:
                flash("Please confirm that you want to permanently delete your account.", "error")
            elif not auth_user or not check_password_hash(auth_user["password_hash"], confirm_password):
                flash("Password verification failed. Account was not deleted.", "error")
            else:
                delete_user_account(user_id)
                session.clear()
                flash("Your account and all associated data have been permanently deleted.", "info")
                return redirect(url_for("main.home"))

        return redirect(url_for("auth.account"))

    prefs = get_user_preferences(user_id)
    mem = get_user_memory(user_id)
    summary = get_user_data_summary(user_id)
    mood_logs = list_mood_logs(user_id, limit=15)
    return render_template(
        "auth/account.html",
        preferences=prefs,
        memory=mem,
        summary=summary,
        mood_logs=mood_logs,
        personalities=current_app.config["AI_PERSONALITIES"],
        remember_me=bool(session.get("remember_me")),
        idle_minutes=current_app.config["SESSION_IDLE_MINUTES"],
    )

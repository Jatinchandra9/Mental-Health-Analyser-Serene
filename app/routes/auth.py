"""Authentication, session expiration, Remember Me, and account settings routes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from functools import wraps
import secrets
from urllib.parse import unquote, urlsplit

from authlib.integrations.base_client import OAuthError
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

from app.database import (
    create_google_user,
    create_user,
    delete_user_account,
    get_user_by_email,
    get_user_by_google_sub,
    get_user_by_id,
    get_user_data_summary,
    get_user_memory,
    get_user_preferences,
    get_user_with_password,
    link_google_account,
    list_mood_logs,
    save_user_memory,
    save_user_preferences,
    unlink_google_account,
    update_google_profile_fields,
    update_user_password,
    update_user_profile,
)
from app.oauth import (
    get_google_client,
    get_google_redirect_uri,
    is_google_oauth_configured,
    verify_google_identity,
)
from app.security import (
    COMMON_PASSWORDS,
    hash_password,
    needs_rehash,
    rate_limiter,
    rotate_csrf_token,
    validate_llm_endpoint,
    validate_password_strength,
    verify_password,
)

auth_bp = Blueprint("auth", __name__)


def _validate_password_strength(password: str, *, name: str = "", email: str = "") -> str | None:
    return validate_password_strength(password, name=name, email=email)


def _is_safe_redirect(target: str | None) -> bool:
    if not target:
        return False
    cleaned = str(target).strip()
    decoded = unquote(cleaned)
    if (
        "\\" in cleaned
        or "\\" in decoded
        or "@" in cleaned
        or cleaned.startswith("//")
        or decoded.startswith("//")
        or any(ord(c) < 32 for c in cleaned)
    ):
        return False
    parts = urlsplit(cleaned)
    return not parts.scheme and not parts.netloc and cleaned.startswith("/")


def _establish_authenticated_session(user_id: int, *, remember: bool, auth_method: str) -> None:
    """Rotate Flask session ID & CSRF token cleanly to prevent session fixation."""
    session.clear()
    session["session_id"] = secrets.token_urlsafe(24)
    session["user_id"] = int(user_id)
    session["remember_me"] = bool(remember)
    session["auth_method"] = auth_method
    session["last_activity"] = datetime.now(timezone.utc).isoformat()
    rotate_csrf_token()
    session.permanent = bool(remember)
    session.modified = True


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
    g.session_expired = False

    if request.path.startswith("/static/"):
        return

    user_id = session.get("user_id")
    if user_id is None:
        return

    now = datetime.now(timezone.utc)
    if not session.get("remember_me"):
        last_raw = session.get("last_activity")
        idle_limit = timedelta(minutes=current_app.config.get("SESSION_IDLE_MINUTES", 60))
        if last_raw:
            try:
                last_seen = datetime.fromisoformat(str(last_raw))
                if last_seen.tzinfo is None:
                    last_seen = last_seen.replace(tzinfo=timezone.utc)
                if now - last_seen > idle_limit:
                    g.session_expired = True
                    session.clear()
                    flash("Your session expired due to inactivity. Please sign in again.", "info")
                    return
            except (ValueError, TypeError):
                g.session_expired = True
                session.clear()
                return

    user = get_user_by_id(user_id)
    if user is None:
        g.session_expired = True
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
        elif (pw_err := _validate_password_strength(password, name=name, email=email)) is not None:
            error = pw_err
        elif password != confirm:
            error = "Passwords do not match."

        if error is None:
            user = create_user(name, email, hash_password(password))
            if user is None:
                error = "An account with that email already exists."
            else:
                _establish_authenticated_session(user["id"], remember=remember, auth_method="local")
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
            acct_key = f"login_acct:{email or 'empty'}"
            ip_key = f"login_ip:{request.remote_addr}"
            ip_ok, ip_retry = rate_limiter.check(ip_key, 10, 300)
            acct_ok, acct_retry = rate_limiter.check(acct_key, 10, 300)
            bo_ip_ok, bo_ip_retry = rate_limiter.check_backoff(ip_key)
            bo_acct_ok, bo_acct_retry = rate_limiter.check_backoff(acct_key)
            if not (ip_ok and acct_ok and bo_ip_ok and bo_acct_ok):
                retry = max(ip_retry, acct_retry, bo_ip_retry, bo_acct_retry)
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
        elif user is None or not user["password_hash"] or not verify_password(user["password_hash"], password):
            if current_app.config.get("RATE_LIMIT_ENABLED", True):
                rate_limiter.record_failure(f"login_ip:{request.remote_addr}")
                rate_limiter.record_failure(f"login_acct:{email or 'empty'}")
            error = "Invalid email or password."

        if error is None:
            if current_app.config.get("RATE_LIMIT_ENABLED", True):
                rate_limiter.clear_failures(f"login_ip:{request.remote_addr}")
                rate_limiter.clear_failures(f"login_acct:{email or 'empty'}")
            if needs_rehash(user["password_hash"]):
                update_user_password(user["id"], hash_password(password))
            _establish_authenticated_session(user["id"], remember=remember, auth_method="local")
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


@auth_bp.route("/auth/google/login", methods=["GET"])
def google_login():
    """Initiate Google OAuth 2.0 / OpenID Connect authorization with state, nonce & PKCE."""
    if current_app.config.get("RATE_LIMIT_ENABLED", True):
        allowed, retry = rate_limiter.check(f"google_oauth_start:{request.remote_addr}", 20, 300)
        if not allowed:
            flash("Too many Google sign-in attempts. Please wait a moment and try again.", "error")
            return (
                render_template("auth/login.html", form_data={}, next_url=request.args.get("next")),
                429,
                {"Retry-After": str(retry)},
            )

    next_url = request.args.get("next")
    safe_next = next_url if _is_safe_redirect(next_url) else ""
    intent = "link" if (request.args.get("intent") == "link" and g.user is not None) else "login"

    if g.user is not None and intent != "link":
        return redirect(safe_next or url_for("main.dashboard"))

    google_client = get_google_client(current_app)
    if not is_google_oauth_configured(current_app) or google_client is None:
        flash(
            "Google Sign-In is not configured yet. Set GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET in your environment or sign in with email and password.",
            "info",
        )
        fallback = url_for("auth.account") if intent == "link" else url_for("auth.login", next=safe_next or None)
        return redirect(fallback)

    remember = request.args.get("remember_me") in ("1", "on", "true")
    session["google_oauth_context"] = {
        "next": safe_next,
        "remember_me": remember,
        "intent": intent,
        "link_user_id": g.user["id"] if (intent == "link" and g.user) else None,
    }
    try:
        redirect_uri = get_google_redirect_uri(current_app)
        return google_client.authorize_redirect(
            redirect_uri=redirect_uri,
            prompt="select_account",
        )
    except ValueError as exc:
        session.pop("google_oauth_context", None)
        current_app.logger.warning(str(exc))
        flash("Google Sign-In redirect configuration is invalid for this environment.", "error")
        return redirect(url_for("auth.account") if intent == "link" else url_for("auth.login"))
    except Exception:
        session.pop("google_oauth_context", None)
        current_app.logger.warning("Failed to build Google OAuth login redirect.")
        flash("Could not reach Google Sign-In right now. Please try again or use email and password.", "error")
        return redirect(url_for("auth.account") if intent == "link" else url_for("auth.login"))


@auth_bp.route("/auth/google/callback", methods=["GET"])
def google_callback():
    """Handle Google OAuth callback, verify ID token claims, and establish or link user account."""
    if current_app.config.get("RATE_LIMIT_ENABLED", True):
        allowed, retry = rate_limiter.check(f"google_oauth_cb:{request.remote_addr}", 20, 300)
        if not allowed:
            flash("Too many OAuth callback attempts. Please wait a moment.", "error")
            return (
                render_template("auth/login.html", form_data={}, next_url=None),
                429,
                {"Retry-After": str(retry)},
            )

    ctx = session.pop("google_oauth_context", None)
    if not isinstance(ctx, dict):
        ctx = {}
    safe_next = ctx.get("next") if _is_safe_redirect(ctx.get("next")) else ""
    remember = bool(ctx.get("remember_me"))
    intent = ctx.get("intent") or "login"

    def _error_redirect(msg: str, category: str = "error"):
        flash(msg, category)
        if intent == "link" and g.user is not None:
            return redirect(url_for("auth.account"))
        return redirect(url_for("auth.login", next=safe_next or None))

    google_client = get_google_client(current_app)
    if not is_google_oauth_configured(current_app) or google_client is None:
        return _error_redirect("Google Sign-In is not configured on this server.", "info")

    if request.args.get("error"):
        err_code = request.args.get("error", "")
        if err_code == "access_denied":
            return _error_redirect("Google sign-in was cancelled before completion.", "info")
        return _error_redirect("Google sign-in could not be completed. Please try again.")

    try:
        token = google_client.authorize_access_token(
            claims_options={"iss": {"values": ["https://accounts.google.com", "accounts.google.com"]}}
        )
    except OAuthError:
        return _error_redirect("Google sign-in verification failed or expired. Please try again.")
    except Exception:
        current_app.logger.warning("Unexpected Google OAuth token exchange failure.")
        return _error_redirect("Unable to verify Google login right now. Please try again.")
    finally:
        if hasattr(google_client, "token"):
            google_client.token = None

    claims = token.get("userinfo") if isinstance(token, dict) else None
    identity, err = verify_google_identity(
        claims,
        expected_client_id=str(current_app.config.get("GOOGLE_CLIENT_ID") or ""),
    )
    if identity is None:
        return _error_redirect(err or "Google identity verification failed.")

    # Explicit authenticated account linking flow from /account
    if intent == "link":
        if g.user is None or ctx.get("link_user_id") != g.user["id"]:
            return _error_redirect("Please sign in again before linking your Google account.")
        ok, link_err = link_google_account(
            g.user["id"],
            identity["sub"],
            avatar_url=identity["avatar_url"],
            email_verified=True,
        )
        if not ok:
            return _error_redirect(link_err or "Could not link Google account.")
        flash("Google Sign-In has been linked to your account.", "success")
        return redirect(url_for("auth.account"))

    # Case B: Returning Google user matched by immutable Google subject ID
    existing_google = get_user_by_google_sub(identity["sub"])
    if existing_google is not None:
        update_google_profile_fields(
            existing_google["id"],
            avatar_url=identity["avatar_url"],
            email_verified=True,
        )
        _establish_authenticated_session(existing_google["id"], remember=remember, auth_method="google")
        flash(f"Welcome back, {existing_google['name']}!", "success")
        return redirect(safe_next or url_for("main.dashboard"))

    # Case C: Existing email/password user — require password ownership check before linking
    existing_email = get_user_by_email(identity["email"])
    if existing_email is not None:
        if existing_email.get("google_sub") and existing_email["google_sub"] != identity["sub"]:
            return _error_redirect("That email is already associated with a different Google account.")
        if existing_email.get("password_hash"):
            session["pending_google_link"] = {
                "user_id": existing_email["id"],
                "google_sub": identity["sub"],
                "email": identity["email"],
                "avatar_url": identity["avatar_url"],
                "next": safe_next,
                "remember_me": remember,
                "expires_at": (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat(),
            }
            flash("An account already exists with this email. Enter your password once to link Google Sign-In.", "info")
            return redirect(url_for("auth.google_link"))

    # Case A: Brand-new Google user
    created = create_google_user(
        identity["name"],
        identity["email"],
        identity["sub"],
        avatar_url=identity["avatar_url"],
        email_verified=True,
    )
    if created is None:
        created = get_user_by_google_sub(identity["sub"])
    if created is None:
        return _error_redirect("Could not complete Google registration right now. Please try again.")

    _establish_authenticated_session(created["id"], remember=remember, auth_method="google")
    flash(f"Welcome, {created['name']}! Your account is ready.", "success")
    return redirect(safe_next or url_for("main.dashboard"))


@auth_bp.route("/auth/google/link", methods=["GET", "POST"])
def google_link():
    """Verify existing account password before linking an unlinked Google login."""
    pending = session.get("pending_google_link")
    if not isinstance(pending, dict):
        flash("No pending Google account link was found. Please try signing in again.", "info")
        return redirect(url_for("auth.login"))

    try:
        expires_at = datetime.fromisoformat(str(pending.get("expires_at") or ""))
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        if datetime.now(timezone.utc) > expires_at:
            session.pop("pending_google_link", None)
            flash("Linking session expired. Please click Continue with Google again.", "info")
            return redirect(url_for("auth.login"))
    except (ValueError, TypeError):
        session.pop("pending_google_link", None)
        return redirect(url_for("auth.login"))

    if request.method == "POST":
        if request.form.get("cancel_link") == "1":
            session.pop("pending_google_link", None)
            flash("Google linking cancelled.", "info")
            return redirect(url_for("auth.login"))

        if current_app.config.get("RATE_LIMIT_ENABLED", True):
            link_key = f"google_link:{request.remote_addr}"
            allowed, retry = rate_limiter.check(link_key, 10, 300)
            bo_ok, bo_retry = rate_limiter.check_backoff(link_key)
            if not allowed or not bo_ok:
                flash("Too many verification attempts. Please wait a moment and try again.", "error")
                return (
                    render_template("auth/google_link.html", pending_email=pending.get("email", "")),
                    429,
                    {"Retry-After": str(max(retry, bo_retry))},
                )

        password = request.form.get("password", "")
        target_user = get_user_with_password(int(pending["user_id"]))
        if (
            not target_user
            or not target_user.get("password_hash")
            or not password
            or not verify_password(target_user["password_hash"], password)
        ):
            if current_app.config.get("RATE_LIMIT_ENABLED", True):
                rate_limiter.record_failure(f"google_link:{request.remote_addr}")
            flash("Incorrect password. Ownership could not be verified.", "error")
            return render_template("auth/google_link.html", pending_email=pending.get("email", "")), 400

        if current_app.config.get("RATE_LIMIT_ENABLED", True):
            rate_limiter.clear_failures(f"google_link:{request.remote_addr}")
        if needs_rehash(target_user["password_hash"]):
            update_user_password(target_user["id"], hash_password(password))

        ok, link_err = link_google_account(
            target_user["id"],
            pending["google_sub"],
            avatar_url=pending.get("avatar_url", ""),
            email_verified=True,
        )
        session.pop("pending_google_link", None)
        if not ok:
            flash(link_err or "Could not link Google account.", "error")
            return redirect(url_for("auth.login"))

        safe_next = pending.get("next") if _is_safe_redirect(pending.get("next")) else ""
        remember = bool(pending.get("remember_me"))
        _establish_authenticated_session(target_user["id"], remember=remember, auth_method="local+google")
        flash("Google Sign-In is now linked to your account.", "success")
        return redirect(safe_next or url_for("main.dashboard"))

    return render_template("auth/google_link.html", pending_email=pending.get("email", ""))


@auth_bp.route("/logout", methods=["POST"])
def logout():
    """Sign out and clear the session."""
    session.clear()
    flash("You have been signed out.", "info")
    return redirect(url_for("auth.login"))


@auth_bp.route("/account", methods=["GET", "POST"])
@login_required
def account():
    """Account settings: profile, password, Google linking, preferences, AI memory, mood log, delete."""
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
            if current_app.config.get("RATE_LIMIT_ENABLED", True):
                pw_key = f"acct_pw:{user_id}"
                ok_rl, retry_rl = rate_limiter.check(pw_key, 10, 300)
                ok_bo, retry_bo = rate_limiter.check_backoff(pw_key)
                if not ok_rl or not ok_bo:
                    flash("Too many password verification attempts. Please wait before trying again.", "error")
                    return redirect(url_for("auth.account")), 429, {"Retry-After": str(max(retry_rl, retry_bo))}

            current_pw = request.form.get("current_password", "")
            new_pw = request.form.get("new_password", "")
            confirm_pw = request.form.get("confirm_password", "")
            auth_user = get_user_with_password(user_id)
            has_existing_pw = bool(auth_user and auth_user["password_hash"])
            if not auth_user:
                flash("Account not found.", "error")
            elif has_existing_pw and not verify_password(auth_user["password_hash"], current_pw):
                if current_app.config.get("RATE_LIMIT_ENABLED", True):
                    rate_limiter.record_failure(f"acct_pw:{user_id}")
                flash("Current password is incorrect.", "error")
            elif (pw_err := _validate_password_strength(
                new_pw, name=auth_user.get("name", ""), email=auth_user.get("email", "")
            )) is not None:
                flash(pw_err, "error")
            elif new_pw != confirm_pw:
                flash("New passwords do not match.", "error")
            else:
                if current_app.config.get("RATE_LIMIT_ENABLED", True):
                    rate_limiter.clear_failures(f"acct_pw:{user_id}")
                update_user_password(user_id, hash_password(new_pw))
                if auth_user.get("google_sub"):
                    link_google_account(user_id, auth_user["google_sub"])
                flash(
                    "Password updated successfully." if has_existing_pw else "Password set successfully.",
                    "success",
                )

        elif action == "unlink_google":
            ok, msg = unlink_google_account(user_id)
            flash("Google Sign-In disconnected from your account." if ok else (msg or "Could not disconnect."), "info" if ok else "error")

        elif action == "update_preferences":
            ai_personality = request.form.get("ai_personality", "empathetic")
            theme = request.form.get("theme", "light")
            model = request.form.get("model", "rf")
            show_ml_badges = request.form.get("show_ml_badges") in ("1", "on", "true")
            store_sensitive = request.form.get("store_sensitive_chat_details") in ("1", "on", "true")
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
                    "store_sensitive_chat_details": store_sensitive,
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
            if current_app.config.get("RATE_LIMIT_ENABLED", True):
                del_key = f"acct_del:{user_id}"
                ok_rl, retry_rl = rate_limiter.check(del_key, 8, 300)
                ok_bo, retry_bo = rate_limiter.check_backoff(del_key)
                if not ok_rl or not ok_bo:
                    flash("Too many verification attempts. Please wait before trying again.", "error")
                    return redirect(url_for("auth.account")), 429, {"Retry-After": str(max(retry_rl, retry_bo))}

            confirm_password = request.form.get("delete_password", "")
            confirm_phrase = request.form.get("delete_confirm_phrase", "").strip().upper()
            confirm_check = request.form.get("confirm_delete") in ("1", "on", "true")
            auth_user = get_user_with_password(user_id)
            has_existing_pw = bool(auth_user and auth_user["password_hash"])
            verified = (
                bool(auth_user)
                and (
                    verify_password(auth_user["password_hash"], confirm_password)
                    if has_existing_pw
                    else confirm_phrase == "DELETE"
                )
            )
            if not confirm_check:
                flash("Please confirm that you want to permanently delete your account.", "error")
            elif not verified:
                if current_app.config.get("RATE_LIMIT_ENABLED", True):
                    rate_limiter.record_failure(f"acct_del:{user_id}")
                flash(
                    "Password verification failed. Account was not deleted."
                    if has_existing_pw
                    else 'Please type "DELETE" to confirm account deletion.',
                    "error",
                )
            else:
                delete_user_account(user_id)
                session.clear()
                flash("Your account and all associated data have been permanently deleted.", "info")
                return redirect(url_for("main.home"))

        return redirect(url_for("auth.account"))

    prefs = g.user_preferences or get_user_preferences(user_id)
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

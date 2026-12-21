"""Primary HTML page routes."""

from flask import Blueprint, render_template

main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def chat():
    """Render the Chat Assistant page."""
    return render_template("main/chat.html")


@main_bp.route("/analyzer")
def analyzer():
    """Render the Emotion & Distress Analyzer page."""
    return render_template("main/analyzer.html")


@main_bp.route("/dass")
def dass():
    """Render the DASS-21 Clinical Check-in page."""
    return render_template("main/dass.html")


@main_bp.route("/dashboard")
def dashboard():
    """Render the Personal Wellness Dashboard page."""
    return render_template("main/personal_dashboard.html")


@main_bp.route("/mood")
def mood():
    """Render the dedicated Mood Tracker page."""
    return render_template("main/mood.html")


@main_bp.route("/journal")
def journal():
    """Render the dedicated peaceful Journal page."""
    return render_template("main/journal.html")


@main_bp.route("/reports")
def reports():
    """Render the Analysis Reports & ML Benchmarks page."""
    return render_template("main/reports.html")


@main_bp.route("/memory")
def memory():
    """Render the Personalized AI Memory & Review page."""
    return render_template("main/memory.html")


@main_bp.route("/models")
def models():
    """Render the ML Model & Dataset Benchmark Dashboard page."""
    return render_template("main/dashboard.html")


@main_bp.route("/privacy")
def privacy():
    """Render the Help, Support & Privacy Notice page."""
    return render_template("main/privacy.html")

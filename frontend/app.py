import os
import json
import html
import time
from io import BytesIO

import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go


# --------------------------------------------------
# CONFIGURATION AND SESSION STATE
# --------------------------------------------------

st.set_page_config(
    page_title="InsightFlow | AI Data Analyst",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BACKEND_URL = os.getenv(
    "BACKEND_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

MAX_FILE_SIZE_MB = 10
BACKEND_STARTUP_TIMEOUT_SECONDS = 300
BACKEND_RETRY_INTERVAL_SECONDS = 4
BACKEND_HEALTH_TIMEOUT = (3, 5)

for key, default in {
    "uploaded_dataset": None,
    "preview_df": None,
    "analysis_result": None,
    "analysis_dataset_id": None,
    "analysis_error": None,
    "pdf_report_bytes": None,
    "pdf_report_filename": "insightflow_analysis_report.pdf",
    "pdf_report_error": None,
    "_scroll_target": None,
    "_show_analysis_success": False,
    "backend_ready": False,
    "backend_startup_started_at": None,
    "backend_startup_error": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def auto_scroll_to(anchor_id):
    """Smooth-scroll the parent Streamlit page to a specific anchor element."""
    components.html(
        f'<script>'
        f'setTimeout(function() {{'
        f'  var doc = window.parent.document;'
        f'  var el = doc.getElementById("{anchor_id}");'
        f'  if (el) {{'
        f'    el.scrollIntoView({{ behavior: "smooth", block: "start" }});'
        f'  }}'
        f'}}, 300);'
        f'</script>',
        height=0,
    )


def hide_uploader_size_hint():
    """Safely hide only the '200MB per file • CSV' text without touching the Upload button."""
    components.html(
        """
        <script>
        (function() {
          function hideLimit() {
            try {
              var doc = window.parent.document;
              var uploader = doc.querySelector('[data-testid="stFileUploader"]');
              if (!uploader) return;
              uploader.querySelectorAll('small, span, p, div').forEach(function(el) {
                if (el.closest('button')) return;
                if (el.querySelector('button')) return;
                var text = (el.textContent || '').trim();
                if (/per\\s*file/i.test(text) && text.length < 60) {
                  el.style.setProperty('display', 'none', 'important');
                }
              });
            } catch (e) {}
          }
          hideLimit();
          setTimeout(hideLimit, 250);
          setTimeout(hideLimit, 800);
          setTimeout(hideLimit, 1500);
        })();
        </script>
        """,
        height=0,
    )


def check_backend_health():
    """Return True only when the backend /health endpoint responds successfully."""
    try:
        health = requests.get(
            f"{BACKEND_URL}/health",
            timeout=BACKEND_HEALTH_TIMEOUT,
        )
        return health.status_code == 200
    except requests.RequestException:
        return False


def wait_for_backend_startup():
    """
    Wake the sleeping Render backend and wait until it is healthy.

    Uses an indeterminate spinner rather than a percentage progress bar so the
    user does not interpret a partially filled bar as slow/stalled. Once the
    backend responds, all temporary startup UI is cleared and the app reruns
    cleanly with only the normal connected status shown.
    """
    if st.session_state.get("backend_ready"):
        return True

    if check_backend_health():
        st.session_state.backend_ready = True
        st.session_state.backend_startup_error = None
        st.session_state.backend_startup_started_at = None
        return True

    if st.session_state.get("backend_startup_started_at") is None:
        st.session_state.backend_startup_started_at = time.time()

    start_time = st.session_state.backend_startup_started_at

    message_placeholder = st.empty()
    status_placeholder = st.empty()

    message_placeholder.info(
        "Welcome to InsightFlow! We're starting the AI analysis engine. "
        "Since this application uses free hosting, the backend may take a few "
        "moments to wake up. Please stay on this page. We'll connect automatically."
    )

    waiting_messages = [
        "Waking up the AI analysis engine...",
        "Connecting to InsightFlow services...",
        "Waiting for the backend to respond...",
        "Almost there — finishing backend startup...",
    ]

    attempt = 0

    while True:
        if check_backend_health():
            message_placeholder.empty()
            status_placeholder.empty()

            st.session_state.backend_ready = True
            st.session_state.backend_startup_error = None
            st.session_state.backend_startup_started_at = None
            st.rerun()

        elapsed = time.time() - start_time

        if elapsed >= BACKEND_STARTUP_TIMEOUT_SECONDS:
            st.session_state.backend_startup_error = (
                "We could not connect to the AI analysis engine within a few minutes. "
                "Please try again. The service may still be waking up."
            )
            message_placeholder.empty()
            status_placeholder.empty()
            return False

        spin_text = waiting_messages[attempt % len(waiting_messages)]

        with status_placeholder.container():
            with st.spinner(
                f"{spin_text} ({int(elapsed)}s elapsed — retrying automatically)"
            ):
                time.sleep(BACKEND_RETRY_INTERVAL_SECONDS)

        attempt += 1


def show_backend_startup_error():
    """Show a friendly timeout message and a retry button."""
    st.markdown(
        '<div class="status-pill offline">'
        'Backend did not start in time — please retry'
        '</div>',
        unsafe_allow_html=True,
    )

    st.error(
        st.session_state.backend_startup_error
        or "The AI analysis engine could not be reached. Please try again."
    )

    if st.button(
        "Retry connecting to backend",
        use_container_width=True,
        key="retry_backend_startup",
    ):
        st.session_state.backend_ready = False
        st.session_state.backend_startup_started_at = None
        st.session_state.backend_startup_error = None
        st.rerun()

    st.stop()


# --------------------------------------------------
# CUSTOM RESPONSIVE DESIGN
# --------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

    :root {
        --primary: #6366f1;
        --primary-dark: #4f46e5;
        --primary-darker: #3730a3;
        --primary-light: #a5b4fc;
        --primary-soft: #eef2ff;
        --accent: #8b5cf6;
        --pink: #ec4899;
        --green: #10b981;
        --text: #0f172a;
        --text-secondary: #475569;
        --muted: #64748b;
        --border: #e2e8f0;
        --border-subtle: #f1f5f9;
        --background: #f8fafc;
        --surface: #ffffff;
    }

    .stApp {
        background: var(--background);
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--text);
    }

    .main .block-container {
        max-width: 1200px;
        padding: 2.5rem 3rem 5rem;
    }

    #dataset-preview-anchor,
    #analysis-results-anchor {
        scroll-margin-top: 90px;
    }

    /* ---------- Animations ---------- */
    @keyframes shimmerBg {
        0%, 100% { background-position: 0% 50%; }
        50%      { background-position: 100% 50%; }
    }
    @keyframes pulseShadow {
        0%, 100% { box-shadow: 0 12px 35px -8px rgba(139, 92, 246, 0.6); }
        50%      { box-shadow: 0 12px 35px -8px rgba(139, 92, 246, 0.6), 0 0 0 8px rgba(139, 92, 246, 0.08); }
    }
    @keyframes bounceDown {
        0%, 100% { transform: translateY(0); }
        50%      { transform: translateY(10px); }
    }
    @keyframes pulseBadge {
        0%, 100% { box-shadow: 0 0 0 4px rgba(99, 102, 241, 0.15), 0 4px 12px rgba(99, 102, 241, 0.4); }
        50%      { box-shadow: 0 0 0 10px rgba(99, 102, 241, 0.05), 0 4px 12px rgba(99, 102, 241, 0.4); }
    }
    @keyframes pulseHint {
        0%, 100% { transform: scale(1); box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.4); }
        50%      { transform: scale(1.015); box-shadow: 0 0 0 10px rgba(245, 158, 11, 0); }
    }
    @keyframes slideIn {
        from { opacity: 0; transform: translateY(-12px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    @keyframes heroShift {
        0%, 100% { background-position: 0% 50%; }
        50%      { background-position: 100% 50%; }
    }
    @keyframes pulse {
        0%, 100% { box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.2); }
        50%      { box-shadow: 0 0 0 6px rgba(16, 185, 129, 0.05); }
    }

    /* ---------- Brand ---------- */
    .brand {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 1.5rem;
    }
    .brand-icon {
        width: 46px;
        height: 46px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 13px;
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #ec4899 100%);
        background-size: 200% 200%;
        animation: shimmerBg 5s ease infinite;
        color: white;
        font-size: 22px;
        box-shadow: 0 6px 18px rgba(139, 92, 246, 0.4);
    }
    .brand-name {
        color: var(--text);
        font-size: 20px;
        font-weight: 800;
        letter-spacing: -0.4px;
        line-height: 1.2;
    }
    .brand-caption {
        color: var(--muted);
        font-size: 10.5px;
        font-weight: 700;
        letter-spacing: 0.8px;
        text-transform: uppercase;
    }

    /* ---------- Status pills ---------- */
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 9px;
        padding: 9px 16px;
        border-radius: 999px;
        font-size: 12.5px;
        font-weight: 600;
        margin-bottom: 1.25rem;
        border: 1px solid;
    }
    .status-pill::before {
        content: '';
        width: 8px;
        height: 8px;
        border-radius: 50%;
        display: inline-block;
        flex-shrink: 0;
    }
    .status-pill.online {
        background: #ecfdf5;
        color: #047857;
        border-color: #a7f3d0;
    }
    .status-pill.online::before {
        background: #10b981;
        box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.2);
        animation: pulse 2s ease-in-out infinite;
    }
    .status-pill.offline {
        background: #fef2f2;
        color: #b91c1c;
        border-color: #fecaca;
    }
    .status-pill.offline::before {
        background: #ef4444;
    }

    /* ---------- Stepper ---------- */
    .stepper {
        display: flex;
        align-items: center;
        justify-content: center;
        margin: 8px 0 36px;
        padding: 24px 20px;
        background: var(--surface);
        border-radius: 20px;
        border: 1px solid var(--border);
        box-shadow: 0 6px 24px -10px rgba(99, 102, 241, 0.2);
    }
    .stepper .step {
        display: flex;
        align-items: center;
        gap: 12px;
        opacity: 0.45;
        transition: all 0.3s ease;
    }
    .stepper .step.active,
    .stepper .step.completed {
        opacity: 1;
    }
    .stepper .step-badge {
        width: 44px;
        height: 44px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 18px;
        background: #e2e8f0;
        color: #94a3b8;
        border: 2px solid #e2e8f0;
        flex-shrink: 0;
        transition: all 0.3s ease;
    }
    .stepper .step.active .step-badge {
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        color: white;
        border-color: transparent;
        animation: pulseBadge 2s ease-in-out infinite;
    }
    .stepper .step.completed .step-badge {
        background: linear-gradient(135deg, #10b981, #059669);
        color: white;
        border-color: transparent;
    }
    .stepper .step-label {
        font-size: 14px;
        font-weight: 700;
        color: #64748b;
        white-space: nowrap;
        transition: color 0.3s ease;
    }
    .stepper .step.active .step-label {
        color: #0f172a;
    }
    .stepper .step.completed .step-label {
        color: #059669;
    }
    .stepper .step-connector {
        flex: 1;
        height: 3px;
        background: #e2e8f0;
        margin: 0 16px;
        max-width: 90px;
        min-width: 24px;
        border-radius: 2px;
        transition: all 0.3s ease;
    }
    .stepper .step-connector.completed {
        background: linear-gradient(90deg, #10b981, #6366f1);
    }

    /* ---------- Welcome banner ---------- */
    .welcome-banner {
        background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
        border: 2px solid #fbbf24;
        border-radius: 18px;
        padding: 24px 28px;
        margin-bottom: 28px;
        animation: slideIn 0.5s ease-out;
    }
    .welcome-title {
        font-size: 19px;
        font-weight: 800;
        color: #78350f;
        margin-bottom: 10px;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .welcome-steps {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
        font-size: 14px;
        color: #92400e;
        font-weight: 700;
    }
    .welcome-steps .arrow {
        color: #d97706;
        font-size: 16px;
    }

    /* ---------- Hero ---------- */
    .hero {
        position: relative;
        padding: 52px 48px;
        border-radius: 24px;
        color: white;
        margin-bottom: 32px;
        overflow: hidden;
        background: linear-gradient(135deg, #1e1b4b 0%, #312e81 35%, #4338ca 65%, #6366f1 100%);
        background-size: 200% 200%;
        animation: heroShift 14s ease infinite;
        box-shadow: 0 20px 50px -20px rgba(49, 46, 129, 0.6);
    }
    .hero::before {
        content: '';
        position: absolute;
        inset: 0;
        background-image:
            radial-gradient(circle at 20% 20%, rgba(139, 92, 246, 0.4), transparent 45%),
            radial-gradient(circle at 80% 80%, rgba(236, 72, 153, 0.25), transparent 45%);
        pointer-events: none;
    }
    .hero::after {
        content: '';
        position: absolute;
        inset: 0;
        background-image:
            linear-gradient(rgba(255, 255, 255, 0.05) 1px, transparent 1px),
            linear-gradient(90deg, rgba(255, 255, 255, 0.05) 1px, transparent 1px);
        background-size: 40px 40px;
        opacity: 0.55;
        pointer-events: none;
    }
    .hero h1 {
        position: relative;
        z-index: 1;
        color: white;
        font-size: clamp(30px, 4.2vw, 52px);
        font-weight: 800;
        line-height: 1.1;
        letter-spacing: -1.8px;
        margin: 0 0 16px;
        max-width: 720px;
    }
    .hero p {
        position: relative;
        z-index: 1;
        color: #c7d2fe;
        font-size: 15px;
        line-height: 1.75;
        max-width: 660px;
        margin: 0;
    }
    .hero-highlight {
        background: linear-gradient(90deg, #a5b4fc, #c4b5fd, #f0abfc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }

    /* ---------- Section headers (subsections) ---------- */
    .section-heading {
        color: var(--text);
        font-size: 20px;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin: 24px 0 6px;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .section-heading::before {
        content: '';
        width: 4px;
        height: 20px;
        background: linear-gradient(180deg, var(--primary), var(--accent));
        border-radius: 2px;
        flex-shrink: 0;
    }
    .section-description {
        color: var(--muted);
        font-size: 14px;
        line-height: 1.7;
        margin-bottom: 18px;
        padding-left: 14px;
    }

    /* ---------- Step section headers (main flow) ---------- */
    .step-header {
        display: flex;
        align-items: flex-start;
        gap: 20px;
        margin: 28px 0 22px;
        padding: 24px 26px;
        background: var(--surface);
        border-radius: 18px;
        border: 1px solid var(--border);
        box-shadow: 0 4px 20px -8px rgba(0, 0, 0, 0.05);
        transition: all 0.3s ease;
    }
    .step-header.active {
        border-color: var(--primary);
        background: linear-gradient(135deg, #f5f3ff 0%, #eef2ff 100%);
        box-shadow: 0 10px 34px -10px rgba(99, 102, 241, 0.3);
    }
    .step-header.completed {
        border-color: var(--green);
        background: linear-gradient(135deg, #ecfdf5 0%, #f0fdf4 100%);
    }
    .step-header .step-badge {
        width: 60px;
        height: 60px;
        border-radius: 18px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 24px;
        background: #e2e8f0;
        color: #94a3b8;
        flex-shrink: 0;
        transition: all 0.3s ease;
    }
    .step-header.active .step-badge {
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        color: white;
        box-shadow: 0 0 0 4px rgba(99, 102, 241, 0.15);
    }
    .step-header.completed .step-badge {
        background: linear-gradient(135deg, #10b981, #059669);
        color: white;
    }
    .step-title {
        font-size: 20px;
        font-weight: 800;
        color: var(--text);
        margin-bottom: 4px;
        letter-spacing: -0.5px;
    }
    .step-description {
        font-size: 14px;
        color: var(--muted);
        line-height: 1.6;
    }

    /* ---------- Feature cards ---------- */
    .feature-card {
        position: relative;
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 22px;
        min-height: 160px;
        height: 100%;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
        overflow: hidden;
    }
    .feature-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: linear-gradient(90deg, var(--primary), var(--accent), var(--pink));
        opacity: 0;
        transition: opacity 0.25s;
    }
    .feature-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 24px -8px rgba(99, 102, 241, 0.15);
        border-color: var(--primary-light);
    }
    .feature-card:hover::before {
        opacity: 1;
    }
    .feature-icon {
        width: 44px;
        height: 44px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 12px;
        background: var(--primary-soft);
        font-size: 21px;
        margin-bottom: 14px;
    }
    .feature-title {
        color: var(--text);
        font-size: 15px;
        font-weight: 700;
        margin-bottom: 6px;
        letter-spacing: -0.2px;
    }
    .feature-description {
        color: var(--text-secondary);
        font-size: 13px;
        line-height: 1.6;
    }

    /* ---------- Celebration banners ---------- */
    .celebration-banner {
        display: flex;
        align-items: center;
        gap: 20px;
        padding: 24px 28px;
        border-radius: 18px;
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 50%, #a7f3d0 100%);
        border: 2px solid #6ee7b7;
        margin: 26px 0 8px;
        animation: slideIn 0.5s ease-out;
        box-shadow: 0 10px 30px -10px rgba(16, 185, 129, 0.3);
    }
    .celebration-emoji {
        font-size: 42px;
        flex-shrink: 0;
    }
    .celebration-title {
        font-size: 18px;
        font-weight: 800;
        color: #065f46;
        margin-bottom: 4px;
        letter-spacing: -0.3px;
    }
    .celebration-text {
        font-size: 14px;
        color: #047857;
        line-height: 1.6;
    }

    /* ---------- Pointer hints ---------- */
    .pointer-hint {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 12px;
        padding: 16px 20px;
        margin: 16px 0;
        background: linear-gradient(135deg, #fef3c7, #fde68a);
        border: 2px dashed #f59e0b;
        border-radius: 14px;
        color: #92400e;
        font-weight: 800;
        font-size: 15px;
        animation: pulseHint 2s ease-in-out infinite;
        text-align: center;
    }
    .pointer-hint.purple {
        background: linear-gradient(135deg, #ede9fe, #ddd6fe);
        border-color: #8b5cf6;
        color: #5b21b6;
    }
    .pointer-emoji {
        font-size: 24px;
        animation: bounceDown 1.5s ease-in-out infinite;
    }

    /* ---------- Requirements box ---------- */
    .requirements {
        background: linear-gradient(135deg, #fafaff, #f5f3ff);
        border: 1px solid #e0e7ff;
        padding: 16px 20px;
        border-radius: 12px;
        color: #4338ca;
        font-size: 12.5px;
        line-height: 2;
        margin-top: 16px;
    }
    .requirements b {
        color: #312e81;
        font-weight: 800;
    }

    /* ---------- Success card ---------- */
    .success-card {
        background: linear-gradient(135deg, #ecfdf5, #f0fdf4);
        border: 1px solid #a7f3d0;
        border-radius: 14px;
        padding: 18px 22px;
        margin: 18px 0;
        animation: slideIn 0.4s ease-out;
    }
    .success-title {
        color: #047857;
        font-weight: 800;
        font-size: 15px;
        margin-bottom: 4px;
    }
    .success-description {
        color: #065f46;
        font-size: 13px;
        line-height: 1.6;
    }

    /* ---------- Insight cards ---------- */
    .insight-card {
        position: relative;
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 18px 20px 18px 22px;
        margin-bottom: 12px;
        transition: all 0.2s;
        overflow: hidden;
    }
    .insight-card::before {
        content: '';
        position: absolute;
        left: 0;
        top: 0;
        bottom: 0;
        width: 4px;
        background: linear-gradient(180deg, var(--primary), var(--accent));
    }
    .insight-card:hover {
        border-color: var(--primary-light);
        box-shadow: 0 4px 12px -4px rgba(99, 102, 241, 0.1);
    }
    .insight-heading {
        color: var(--text);
        font-size: 14px;
        font-weight: 800;
        margin-bottom: 8px;
        letter-spacing: -0.2px;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .insight-number {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 24px;
        height: 24px;
        border-radius: 50%;
        background: linear-gradient(135deg, var(--primary), var(--accent));
        color: white;
        font-size: 12px;
        font-weight: 800;
        flex-shrink: 0;
    }
    .insight-text {
        color: var(--text-secondary);
        font-size: 13.5px;
        line-height: 1.7;
    }

    /* ---------- Recommendation cards ---------- */
    .recommendation-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 10px;
        transition: all 0.2s;
    }
    .recommendation-card:hover {
        border-color: var(--primary-light);
        box-shadow: 0 4px 12px -4px rgba(99, 102, 241, 0.1);
    }
    .recommendation-category {
        display: flex;
        align-items: center;
        gap: 6px;
        color: var(--primary-dark);
        font-size: 11px;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        margin-bottom: 6px;
    }
    .rec-icon {
        font-size: 13px;
    }
    .recommendation-text {
        color: var(--text-secondary);
        font-size: 13.5px;
        line-height: 1.7;
    }

    /* ---------- Report preview ---------- */
    .report-preview {
        background: linear-gradient(135deg, #ffffff, #fafaff);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 24px;
        margin: 12px 0;
    }

    /* ---------- Footer ---------- */
    .footer {
        border-top: 1px solid var(--border);
        margin-top: 60px;
        padding-top: 24px;
        color: var(--muted);
        font-size: 12px;
        text-align: center;
        line-height: 1.9;
    }
    .footer b {
        color: var(--primary-dark);
        font-weight: 800;
    }

    /* ---------- Buttons (general) ---------- */
    .stButton > button,
    .stFormSubmitButton > button,
    [data-testid="stFormSubmitButton"] > button,
    .stDownloadButton > button,
    [data-testid="stDownloadButton"] > button {
        background: linear-gradient(135deg, var(--primary), var(--primary-dark));
        color: white !important;
        border: 0;
        border-radius: 12px;
        min-height: 52px;
        font-weight: 700;
        font-size: 14.5px;
        letter-spacing: -0.1px;
        transition: all 0.25s ease;
        box-shadow: 0 6px 18px -4px rgba(99, 102, 241, 0.4);
    }
    .stButton > button:hover,
    .stFormSubmitButton > button:hover,
    [data-testid="stFormSubmitButton"] > button:hover,
    .stDownloadButton > button:hover,
    [data-testid="stDownloadButton"] > button:hover {
        background: linear-gradient(135deg, var(--primary-dark), var(--primary-darker));
        color: white !important;
        transform: translateY(-2px);
        box-shadow: 0 10px 24px -6px rgba(99, 102, 241, 0.55);
    }
    .stButton > button:disabled,
    .stFormSubmitButton > button:disabled,
    [data-testid="stFormSubmitButton"] > button:disabled,
    .stDownloadButton > button:disabled {
        background: #cbd5e1 !important;
        color: #64748b !important;
        box-shadow: none !important;
        transform: none !important;
        animation: none !important;
        cursor: not-allowed !important;
    }

    /* ---------- Upload button (ULTRA prominent) ---------- */
    [data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stFileUploader"]) .stButton > button,
    [data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stFileUploader"]) [data-testid="stButton"] > button {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 25%, #ec4899 50%, #8b5cf6 75%, #6366f1 100%) !important;
        background-size: 300% 300% !important;
        color: white !important;
        border: 0 !important;
        border-radius: 18px !important;
        min-height: 72px !important;
        font-size: 19px !important;
        font-weight: 800 !important;
        letter-spacing: -0.3px !important;
        animation: shimmerBg 4s ease infinite, pulseShadow 2s ease-in-out infinite !important;
        text-transform: none !important;
        white-space: normal !important;
        height: auto !important;
        padding: 16px 24px !important;
        line-height: 1.45 !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stFileUploader"]) .stButton > button:hover,
    [data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stFileUploader"]) [data-testid="stButton"] > button:hover {
        transform: translateY(-3px) scale(1.01) !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stFileUploader"]) .stButton > button:disabled,
    [data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stFileUploader"]) [data-testid="stButton"] > button:disabled {
        background: #cbd5e1 !important;
        animation: none !important;
        box-shadow: none !important;
        color: #64748b !important;
    }

    /* ---------- Run analysis button (ULTRA prominent) ---------- */
    [data-testid="stForm"] [data-testid="stFormSubmitButton"] > button,
    [data-testid="stForm"] .stFormSubmitButton > button {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 25%, #ec4899 50%, #8b5cf6 75%, #6366f1 100%) !important;
        background-size: 300% 300% !important;
        min-height: 68px !important;
        font-size: 18px !important;
        font-weight: 800 !important;
        border-radius: 16px !important;
        animation: shimmerBg 4s ease infinite, pulseShadow 2s ease-in-out infinite !important;
    }
    [data-testid="stForm"] [data-testid="stFormSubmitButton"] > button:hover,
    [data-testid="stForm"] .stFormSubmitButton > button:hover {
        transform: translateY(-3px) scale(1.01) !important;
    }
    [data-testid="stForm"] [data-testid="stFormSubmitButton"] > button:disabled {
        background: #cbd5e1 !important;
        animation: none !important;
        box-shadow: none !important;
    }

    /* ---------- File uploader ---------- */
    [data-testid="stFileUploader"] {
        background: linear-gradient(135deg, #f5f3ff 0%, #ede9fe 100%);
        border: 2px dashed #a78bfa;
        border-radius: 20px;
        padding: 20px;
        transition: all 0.3s ease;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: #7c3aed;
        background: linear-gradient(135deg, #ede9fe 0%, #ddd6fe 100%);
        box-shadow: 0 8px 25px -8px rgba(124, 58, 237, 0.3);
    }
    /* Style the Upload button inside the file uploader, keeping it fully visible */
    [data-testid="stFileUploader"] button,
    [data-testid="stFileUploaderDropzone"] button {
        display: inline-flex !important;
        visibility: visible !important;
        opacity: 1 !important;
        background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
        color: white !important;
        border: 0 !important;
        padding: 10px 22px !important;
        font-weight: 700 !important;
        font-size: 14px !important;
        border-radius: 10px !important;
        box-shadow: 0 4px 12px rgba(99, 102, 241, 0.4) !important;
        transition: all 0.2s !important;
    }
    [data-testid="stFileUploader"] button:hover,
    [data-testid="stFileUploaderDropzone"] button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(99, 102, 241, 0.5) !important;
    }

    /* Hide only <small> tags inside uploader (never buttons) */
    [data-testid="stFileUploader"] small {
        display: none !important;
    }

    /* ---------- Metrics ---------- */
    [data-testid="stMetric"] {
        position: relative;
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        transition: all 0.2s;
        overflow: hidden;
    }
    [data-testid="stMetric"]::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: linear-gradient(90deg, var(--primary), var(--accent));
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px -4px rgba(99, 102, 241, 0.15);
        border-color: var(--primary-light);
    }
    [data-testid="stMetricLabel"] {
        color: var(--muted) !important;
        font-size: 11.5px !important;
        font-weight: 700 !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    [data-testid="stMetricValue"] {
        color: var(--text) !important;
        font-size: 26px !important;
        font-weight: 800 !important;
        letter-spacing: -0.5px;
    }

    /* ---------- Dataframes ---------- */
    [data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid var(--border);
    }

    /* ---------- Expanders ---------- */
    [data-testid="stExpander"] {
        border: 1px solid var(--border);
        border-radius: 12px;
        background: var(--surface);
        overflow: hidden;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    [data-testid="stExpander"] summary {
        font-weight: 600;
        font-size: 13.5px;
        color: var(--text);
        padding: 12px 16px;
        transition: background 0.2s;
    }
    [data-testid="stExpander"] summary:hover {
        background: var(--primary-soft);
    }

    /* ---------- Alerts ---------- */
    .stAlert {
        border-radius: 12px;
        padding: 14px 18px;
        font-weight: 500;
    }

    /* ---------- Form ---------- */
    [data-testid="stForm"] {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 26px;
        box-shadow: 0 4px 20px -8px rgba(99, 102, 241, 0.15);
    }

    .stTextArea textarea {
        border-radius: 12px;
        border: 1.5px solid var(--border);
        font-family: 'Inter', sans-serif;
        font-size: 14px;
        padding: 14px;
        transition: all 0.2s;
    }
    .stTextArea textarea:focus {
        border-color: var(--primary);
        box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.12);
    }
    .stTextArea label p {
        font-weight: 700 !important;
        color: var(--text) !important;
        font-size: 14.5px !important;
    }

    /* ---------- Dividers ---------- */
    hr {
        border-color: var(--border-subtle);
        margin: 36px 0;
    }

    /* ---------- Bordered containers ---------- */
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--border);
        border-radius: 16px;
    }

    /* ---------- Responsive ---------- */
    @media(max-width: 768px) {
        .main .block-container {
            padding: 1.25rem 1rem 3rem;
        }
        .hero {
            padding: 32px 24px;
            border-radius: 18px;
        }
        .hero h1 {
            font-size: 30px;
            letter-spacing: -1px;
        }
        .hero p {
            font-size: 13.5px;
        }
        .step-header {
            padding: 18px 18px;
            gap: 14px;
        }
        .step-header .step-badge {
            width: 48px;
            height: 48px;
            font-size: 20px;
        }
        .step-title {
            font-size: 17px;
        }
        .stepper {
            padding: 16px 12px;
        }
        .stepper .step-badge {
            width: 36px;
            height: 36px;
            font-size: 15px;
        }
        .stepper .step-label {
            font-size: 12px;
        }
        .celebration-banner {
            padding: 18px 20px;
            gap: 14px;
        }
        .celebration-emoji {
            font-size: 32px;
        }
        .celebration-title {
            font-size: 15px;
        }
        .stButton > button,
        .stFormSubmitButton > button,
        [data-testid="stFormSubmitButton"] > button {
            width: 100%;
        }
        [data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stFileUploader"]) .stButton > button {
            min-height: 64px !important;
            font-size: 16px !important;
        }
        .stHorizontalBlock {
            flex-wrap: wrap !important;
            gap: 12px !important;
        }
        .stHorizontalBlock > div {
            flex: 1 1 100% !important;
            min-width: 0 !important;
            width: 100% !important;
        }
        [data-testid="stDataFrame"] {
            overflow-x: auto;
        }
    }

    @media(min-width: 769px) and (max-width: 1100px) {
        .main .block-container {
            padding: 1.75rem 2rem 3.5rem;
        }
        .hero {
            padding: 40px 36px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# GENERAL DISPLAY HELPERS
# --------------------------------------------------

def section(title, description=""):
    st.markdown(
        f'<div class="section-heading">{html.escape(str(title))}</div>'
        f'<div class="section-description">{html.escape(str(description))}</div>',
        unsafe_allow_html=True,
    )


def step_section(number, title, description="", active=False, completed=False):
    """Big step header with numbered badge for the main flow."""
    status_class = "completed" if completed else ("active" if active else "")
    badge_content = "✓" if completed else str(number)
    st.markdown(
        f'<div class="step-header {status_class}">'
        f'<div class="step-badge">{badge_content}</div>'
        f'<div class="step-content">'
        f'<div class="step-title">{html.escape(str(title))}</div>'
        f'<div class="step-description">{html.escape(str(description))}</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def metric_cards(items):
    if not items:
        return

    columns = st.columns(len(items))

    for col, (label, value) in zip(columns, items):
        with col:
            st.metric(label, value)


def _format_number(value):
    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float)):
        try:
            if pd.isna(value):
                return "—"

            if float(value).is_integer():
                return f"{value:,.0f}"

            return f"{value:,.2f}"

        except (ValueError, TypeError):
            return value

    return value


# --------------------------------------------------
# IDENTIFIER AND HIGH-CARDINALITY FILTERING
# --------------------------------------------------

def _is_identifier_column(column_name, details, row_count=0):
    """
    Identify columns that should not appear in category summaries.

    Examples:
    order_id
    customer_id
    transaction_id
    UUID fields
    timestamps
    high-cardinality fields
    """

    name = str(column_name).lower().strip()

    identifier_names = (
        "id",
        "identifier",
        "uuid",
        "reference",
        "ref",
        "transaction_code",
        "order_code",
        "customer_code",
    )

    date_names = (
        "date",
        "time",
        "timestamp",
        "datetime",
        "created_at",
        "updated_at",
    )

    if any(word in name for word in identifier_names):
        return True

    if any(word in name for word in date_names):
        return True

    if not isinstance(details, dict):
        return False

    unique_count = details.get("unique_count")

    if unique_count is None:
        distribution = details.get(
            "value_distribution",
            details.get("distribution", {})
        )

        if isinstance(distribution, dict):
            unique_count = len(distribution)

        elif isinstance(distribution, list):
            unique_count = len(distribution)

    if isinstance(unique_count, (int, float)) and row_count > 0:
        if unique_count >= max(20, row_count * 0.20):
            return True

    return False


# --------------------------------------------------
# DATASET PROFILE
# --------------------------------------------------

def display_profile(profile):
    """Show a compact dataset overview."""

    if not profile:
        st.info("Dataset profile is unavailable.")
        return

    metric_cards([
        ("Rows", f'{profile.get("rows", 0):,}'),
        ("Columns", f'{profile.get("columns", 0):,}'),
        ("Numerical fields", len(profile.get("numerical_columns", []))),
        ("Categorical fields", len(profile.get("categorical_columns", []))),
    ])

    with st.expander("View column details"):
        types = profile.get("data_types", {})

        if types:
            st.dataframe(
                [
                    {"Column": name, "Data type": dtype}
                    for name, dtype in types.items()
                ],
                use_container_width=True,
                hide_index=True,
            )


# --------------------------------------------------
# DATA QUALITY
# --------------------------------------------------

def display_quality(quality):
    """Display actionable data quality issues."""

    if not quality:
        st.info("No data quality information is available.")
        return

    missing = quality.get("missing_values", {})
    missing_percentages = quality.get("missing_percentage", {})

    missing_rows = []

    if isinstance(missing, dict):
        for column, details in missing.items():

            if isinstance(details, dict):
                count = details.get(
                    "count",
                    details.get("missing_count", 0)
                )

                percentage = details.get(
                    "percentage",
                    details.get("missing_percentage")
                )

            else:
                count = details
                percentage = missing_percentages.get(column)

            if isinstance(count, (int, float)) and count > 0:

                row = {
                    "Column": column,
                    "Missing values": int(count),
                }

                if isinstance(percentage, (int, float)):
                    row["Missing %"] = f"{percentage:.2f}%"

                missing_rows.append(row)

    duplicate_count = quality.get(
        "duplicate_rows",
        quality.get(
            "duplicate_count",
            quality.get("duplicate_records", 0)
        )
    )

    if isinstance(duplicate_count, dict):
        duplicate_count = duplicate_count.get("count", 0)

    duplicate_count = duplicate_count or 0

    inconsistent = quality.get(
        "inconsistent_categories",
        {}
    ) or {}

    outliers = quality.get(
        "potential_outliers",
        quality.get("outliers", {})
    ) or {}

    outlier_rows = []

    if isinstance(outliers, dict):
        for column, details in outliers.items():

            count = (
                details.get("count", 0)
                if isinstance(details, dict)
                else details
            )

            if isinstance(count, (int, float)) and count > 0:
                outlier_rows.append({
                    "Column": column,
                    "Potential outliers": int(count),
                })

    metric_cards([
        ("Columns with missing data", len(missing_rows)),
        (
            "Duplicate rows",
            f"{int(duplicate_count):,}"
            if isinstance(duplicate_count, (int, float))
            else duplicate_count
        ),
        ("Inconsistent categories", len(inconsistent)),
        ("Columns with outliers", len(outlier_rows)),
    ])

    if missing_rows:
        st.markdown("**Missing values that need attention**")

        st.dataframe(
            missing_rows,
            use_container_width=True,
            hide_index=True,
        )

    if duplicate_count:
        st.warning(
            f"{int(duplicate_count):,} duplicate rows detected. "
            "Review them before removing anything."
        )

    if inconsistent:
        with st.expander("Review inconsistent category labels"):

            for column, values in inconsistent.items():

                if isinstance(values, (list, tuple)):
                    displayed_values = values[:8]

                    st.write(
                        f"**{column}:** "
                        + ", ".join(map(str, displayed_values))
                    )

                    if len(values) > 8:
                        st.caption(
                            f"And {len(values) - 8} more variants."
                        )

                else:
                    st.write(f"**{column}:** {values}")

    if outlier_rows:
        with st.expander("Review potential outliers"):
            st.dataframe(
                outlier_rows,
                use_container_width=True,
                hide_index=True,
            )

    if not missing_rows and not duplicate_count and not inconsistent and not outlier_rows:
        st.success("No notable data quality issues were detected.")


# --------------------------------------------------
# CHART DISPLAY
# --------------------------------------------------

def display_charts(charts, eda_status="success"):
    """Display available charts without hiding partial EDA failures."""

    if eda_status == "failed":
        st.warning(
            "Chart generation was not completed because the EDA analysis failed. "
            "See the EDA diagnostics below for the actual error."
        )
        return

    if not charts or not isinstance(charts, dict):
        if eda_status == "partial_success":
            st.info(
                "No charts were generated successfully. Other EDA sections "
                "may still contain usable results."
            )
        else:
            st.info("No visualizations were generated for this analysis.")
        return

    chart_priority = [
        "histogram",
        "bar",
        "line",
        "scatter",
        "box",
        "heatmap",
        "pie",
    ]

    valid_charts = []

    for chart_name in chart_priority:
        if chart_name in charts and charts[chart_name]:
            valid_charts.append((chart_name, charts[chart_name]))

    for chart_name, chart_data in charts.items():
        if chart_name not in chart_priority and chart_data:
            valid_charts.append((chart_name, chart_data))

    if not valid_charts:
        if eda_status == "partial_success":
            st.info(
                "No usable charts were returned. Some EDA operations "
                "may have failed; check the diagnostics below."
            )
        else:
            st.info("No usable charts were returned.")
        return

    def render_chart(chart_name, chart_data):
        try:
            if isinstance(chart_data, dict):
                figure = go.Figure(chart_data)
            elif hasattr(chart_data, "to_plotly_json"):
                figure = chart_data
            else:
                st.caption(f"{chart_name.title()} chart is unavailable.")
                return

            figure.update_layout(
                height=390,
                margin=dict(l=20, r=20, t=55, b=30),
                template="plotly_white",
                title={
                    "text": chart_name.replace("_", " ").title(),
                    "font": {"size": 17},
                },
            )

            st.plotly_chart(
                figure,
                use_container_width=True,
                config={"displayModeBar": False},
            )

        except Exception as error:
            st.warning(f"Could not display the {chart_name} chart: {error}")

    primary_charts = valid_charts[:4]

    for index in range(0, len(primary_charts), 2):
        columns = st.columns(2)
        for offset, col in enumerate(columns):
            chart_index = index + offset
            if chart_index >= len(primary_charts):
                break
            chart_name, chart_data = primary_charts[chart_index]
            with col:
                render_chart(chart_name, chart_data)

    additional_charts = valid_charts[4:]
    if additional_charts:
        with st.expander(f"View {len(additional_charts)} additional charts"):
            for chart_name, chart_data in additional_charts:
                render_chart(chart_name, chart_data)



# --------------------------------------------------
# EXPLORATORY DATA ANALYSIS
# --------------------------------------------------

def display_eda(eda, profile=None):
    """Display successful EDA sections and expose real failure diagnostics."""

    if not isinstance(eda, dict) or not eda:
        st.info("No EDA results were returned by the backend.")
        return

    eda_status = eda.get("status", "unknown")
    section_status = eda.get("section_status", {}) or {}
    failed_sections = eda.get("failed_sections", []) or []
    errors = eda.get("errors", []) or []
    error_details = eda.get("error_details", {}) or {}

    def section_failed(name):
        status = section_status.get(name)
        if isinstance(status, dict):
            status = status.get("status")
        return (
            status in ("failed", "error", "failure")
            or name in failed_sections
        )

    rendered_sections = 0
    row_count = (profile or {}).get("rows", 0)

    # Numerical summary
    stats = eda.get("descriptive_statistics", {}) or {}
    numerical = (
        stats.get("numerical_statistics", {})
        if isinstance(stats, dict) else {}
    )

    if numerical and not section_failed("descriptive_statistics"):
        rows = []
        for column, values in numerical.items():
            if not isinstance(values, dict):
                continue
            rows.append({
                "Field": column,
                "Average": _format_number(values.get("mean")),
                "Median": _format_number(values.get("median")),
                "Minimum": _format_number(values.get("min", values.get("minimum"))),
                "Maximum": _format_number(values.get("max", values.get("maximum"))),
            })
        if rows:
            st.markdown("**Numerical summary**")
            st.dataframe(rows, use_container_width=True, hide_index=True)
            rendered_sections += 1

    # Category summaries
    category_result = eda.get("categorical_analysis", {}) or {}
    category_map = (
        category_result.get("categorical_analysis", category_result)
        if isinstance(category_result, dict) else {}
    )
    useful_categories = []

    if isinstance(category_map, dict) and not section_failed("categorical_analysis"):
        for column, details in category_map.items():
            if not isinstance(details, dict):
                continue
            if _is_identifier_column(column, details, row_count):
                continue
            top = details.get("top_categories", [])
            if not isinstance(top, list):
                continue
            for item in top[:5]:
                if not isinstance(item, dict):
                    continue
                category = item.get("category", item.get("value", ""))
                count = item.get("count", "")
                percentage = item.get("percentage", item.get("percentage_of_total"))
                useful_categories.append({
                    "Field": column,
                    "Category": str(category)[:60],
                    "Count": count,
                    "Share": f"{percentage:.2f}%" if isinstance(percentage, (int, float)) else "—",
                })

    if useful_categories:
        st.markdown("**Most common categories**")
        st.dataframe(useful_categories, use_container_width=True, hide_index=True)
        rendered_sections += 1

    # Correlations
    correlations = eda.get("correlations", eda.get("correlation_analysis", {})) or {}
    strong_pairs = (
        correlations.get("strong_correlations", [])
        if isinstance(correlations, dict) else []
    )

    if strong_pairs and not section_failed("correlations"):
        rows = []
        for pair in strong_pairs[:8]:
            if not isinstance(pair, dict):
                continue
            rows.append({
                "Fields": f'{pair.get("column_1", "")} ↔ {pair.get("column_2", "")}',
                "Pearson": _format_number(pair.get("pearson_correlation")),
                "Spearman": _format_number(pair.get("spearman_correlation")),
                "Relationship": f'{pair.get("strength", "")} {pair.get("direction", "")}'.strip(),
            })
        if rows:
            st.markdown("**Notable relationships**")
            st.dataframe(rows, use_container_width=True, hide_index=True)
            rendered_sections += 1

    # Time-based trends
    trend_result = eda.get("trend_analysis", {}) or {}
    trends = (
        trend_result.get("trends", trend_result)
        if isinstance(trend_result, dict) else {}
    )
    trend_rows = []

    if isinstance(trends, dict) and not section_failed("trend_analysis"):
        for column, details in trends.items():
            if not isinstance(details, dict) or details.get("status") != "success":
                continue
            change = details.get(
                "overall_change_percentage",
                details.get("overall_change_percent")
            )
            trend_rows.append({
                "Metric": column,
                "Direction": str(details.get("trend_direction", details.get("direction", "Not available"))).replace("_", " ").title(),
                "Overall change": f"{change:+.2f}%" if isinstance(change, (int, float)) else "Not available",
                "Highest period": str(details.get("highest_period", "—"))[:10],
                "Lowest period": str(details.get("lowest_period", "—"))[:10],
            })

    if trend_rows:
        st.markdown("**Time-based patterns**")
        st.dataframe(trend_rows, use_container_width=True, hide_index=True)
        rendered_sections += 1

    # Show the exact failures and tracebacks from the EDA agent.
    has_diagnostics = bool(errors or failed_sections or error_details or eda_status in ("failed", "partial_success"))

    if has_diagnostics:
        with st.expander("EDA diagnostics and errors", expanded=(eda_status == "failed")):
            st.write(f"**EDA status:** {eda_status}")

            if failed_sections:
                st.write("**Failed sections:**")
                st.write(failed_sections)

            if section_status:
                st.write("**Section execution status:**")
                st.json(section_status)

            if errors:
                st.write("**Error messages:**")
                for error in errors:
                    st.write(f"• {error}")

            if error_details:
                st.write("**Detailed tracebacks:**")
                if isinstance(error_details, dict):
                    for section_name, details in error_details.items():
                        st.markdown(f"**{section_name}**")
                        if isinstance(details, str):
                            st.code(details, language="text")
                        else:
                            st.code(str(details), language="text")
                else:
                    st.code(str(error_details), language="text")

    if eda_status == "failed":
        st.error(
            "The EDA Agent failed. Any successful results shown above are "
            "preserved; inspect the diagnostics for the actual exception."
        )
    elif eda_status == "partial_success":
        st.warning(
            "Some EDA sections did not complete. Successful sections are "
            "shown above, and failed sections are listed in the diagnostics."
        )
    elif rendered_sections == 0 and not has_diagnostics:
        st.info("The EDA Agent completed, but no displayable summary sections were returned.")



# --------------------------------------------------
# STATISTICAL ANALYSIS
# --------------------------------------------------

def display_statistical_analysis(statistical):
    """Display concise statistical test findings."""

    if not statistical:
        st.info(
            "No statistical tests were selected for this question. "
            "Ask specifically about significance or hypothesis testing."
        )
        return

    def walk(value, path=""):

        if isinstance(value, dict):

            if any(
                key in value
                for key in ("p_value", "pvalue")
            ):
                yield path, value

            else:
                for key, child in value.items():
                    yield from walk(
                        child,
                        f"{path} / {key}" if path else str(key)
                    )

        elif isinstance(value, list):

            for index, child in enumerate(value):
                yield from walk(
                    child,
                    f"{path} {index + 1}"
                )

    rows = []

    for name, details in walk(statistical):

        p_value = details.get(
            "p_value",
            details.get("pvalue")
        )

        alpha = details.get("alpha", 0.05)

        significant = (
            p_value < alpha
            if isinstance(p_value, (int, float))
            else None
        )

        rows.append({
            "Test": name.replace("_", " ").title(),
            "Finding": details.get(
                "interpretation",
                details.get("decision", "Completed")
            ),
            "P-value": _format_number(p_value),
            "Statistically significant": (
                "Yes" if significant is True
                else "No" if significant is False
                else "Not available"
            ),
        })

    if rows:

        st.dataframe(
            rows,
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.caption(
            "No standard hypothesis-test summary was returned."
        )


# --------------------------------------------------
# KEY INSIGHTS
# --------------------------------------------------

def display_insights(insights):

    if not insights:
        st.info("No key insights were generated.")
        return

    for index, item in enumerate(insights, start=1):

        if isinstance(item, dict):

            heading = str(
                item.get("type", "Finding")
            ).replace("_", " ").title()

            finding = str(
                item.get(
                    "finding",
                    "No description available."
                )
            )

            evidence = item.get("evidence", {})
            caution = item.get("caution")

        else:
            heading = f"Finding {index}"
            finding = str(item)
            evidence = {}
            caution = None

        st.markdown(
            f'<div class="insight-card">'
            f'<div class="insight-heading">'
            f'<span class="insight-number">{index}</span>'
            f'{html.escape(heading)}'
            f'</div>'
            f'<div class="insight-text">'
            f'{html.escape(finding)}'
            f'</div></div>',
            unsafe_allow_html=True,
        )

        if evidence:

            with st.expander(
                f"Evidence for finding {index}"
            ):
                st.write(evidence)

        if caution:
            st.caption(f"Note: {caution}")


# --------------------------------------------------
# RECOMMENDATIONS
# --------------------------------------------------

def display_recommendations(recommendations):

    if not recommendations:
        st.info("No recommendations were generated.")
        return

    for item in recommendations:

        if isinstance(item, dict):

            category = str(
                item.get("area", "Recommendation")
            )

            message = str(
                item.get(
                    "recommendation",
                    "No description available."
                )
            )

        else:
            category = "Recommendation"
            message = str(item)

        st.markdown(
            f'<div class="recommendation-card">'
            f'<div class="recommendation-category">'
            f'<span class="rec-icon">💡</span>'
            f'{html.escape(category)}'
            f'</div>'
            f'<div class="recommendation-text">'
            f'{html.escape(message)}'
            f'</div></div>',
            unsafe_allow_html=True,
        )


# --------------------------------------------------
# COMPACT REPORT PREVIEW
# --------------------------------------------------

def display_report(report):
    """
    Display a compact report preview.
    Do not dump nested diagnostic objects or raw distributions.
    """

    if not report:
        st.info("No report content was returned.")
        return

    st.markdown(
        '<div class="report-preview">'
        '<h3>InsightFlow analysis report</h3>'
        '<p style="color:#64748b; margin:0;">'
        'Summary of the generated analysis.'
        '</p></div>',
        unsafe_allow_html=True,
    )

    executive_summary = report.get(
        "executive_summary",
        report.get("summary")
    )

    if executive_summary:
        st.markdown("**Executive summary**")
        st.write(executive_summary)

    key_insights = report.get(
        "key_insights",
        report.get("insights", [])
    )

    if key_insights:
        st.markdown("**Key insights**")

        for item in key_insights[:8]:

            if isinstance(item, dict):
                st.write(
                    item.get("finding", "Finding available.")
                )
            else:
                st.write(f"• {item}")

    recommendations = report.get(
        "recommendations",
        []
    )

    if recommendations:
        st.markdown("**Recommendations**")

        for item in recommendations[:8]:

            if isinstance(item, dict):
                st.write(
                    item.get(
                        "recommendation",
                        "Recommendation available."
                    )
                )
            else:
                st.write(f"• {item}")

    limitations = report.get("limitations", [])

    if limitations:
        st.markdown("**Limitations**")

        for item in limitations[:6]:
            st.write(f"• {item}")


# --------------------------------------------------
# API ERROR HANDLING
# --------------------------------------------------

def response_error(response):

    try:
        payload = response.json()
        return str(payload.get("detail", payload))

    except (ValueError, AttributeError):
        return response.text or "The request failed."


# --------------------------------------------------
# BRAND HEADER AND BACKEND STATUS
# --------------------------------------------------

st.markdown(
    '<div class="brand">'
    '<div class="brand-icon">✦</div>'
    '<div>'
    '<div class="brand-name">InsightFlow</div>'
    '<div class="brand-caption">Autonomous AI Data Analyst</div>'
    '</div>'
    '</div>',
    unsafe_allow_html=True,
)

if not st.session_state.backend_ready:
    if st.session_state.backend_startup_error:
        show_backend_startup_error()
    else:
        backend_ready_now = wait_for_backend_startup()
        if not backend_ready_now:
            show_backend_startup_error()

backend_online = bool(st.session_state.backend_ready)

if backend_online:
    st.markdown(
        '<div class="status-pill online">Backend connected and ready</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="status-pill offline">'
        'Backend is still starting — please retry'
        '</div>',
        unsafe_allow_html=True,
    )
    st.stop()


# --------------------------------------------------
# STEPPER — shows where the user is in the flow
# --------------------------------------------------

_dataset = st.session_state.uploaded_dataset
_result = st.session_state.analysis_result

if _dataset is None:
    _current_step = 1
elif _result is None:
    _current_step = 2
else:
    _current_step = 3


def _step_class(step_num):
    if step_num < _current_step:
        return "step completed"
    if step_num == _current_step:
        return "step active"
    return "step"


def _connector_class(step_num):
    return "step-connector completed" if step_num < _current_step else "step-connector"


st.markdown(
    f'<div class="stepper">'
    f'<div class="{_step_class(1)}">'
    f'<div class="step-badge">{"✓" if _current_step > 1 else "1"}</div>'
    f'<div class="step-label">Upload Dataset</div>'
    f'</div>'
    f'<div class="{_connector_class(1)}"></div>'
    f'<div class="{_step_class(2)}">'
    f'<div class="step-badge">{"✓" if _current_step > 2 else "2"}</div>'
    f'<div class="step-label">Ask a Question</div>'
    f'</div>'
    f'<div class="{_connector_class(2)}"></div>'
    f'<div class="{_step_class(3)}">'
    f'<div class="step-badge">3</div>'
    f'<div class="step-label">Get Insights</div>'
    f'</div>'
    f'</div>',
    unsafe_allow_html=True,
)


# --------------------------------------------------
# WELCOME BANNER (new users, no dataset yet)
# --------------------------------------------------

if _dataset is None:
    st.markdown(
        '<div class="welcome-banner">'
        '<div class="welcome-title">👋 Welcome! Let\'s analyze your data in 3 simple steps</div>'
        '<div class="welcome-steps">'
        '<span>1️⃣ Upload CSV</span>'
        '<span class="arrow">→</span>'
        '<span>2️⃣ Ask a question</span>'
        '<span class="arrow">→</span>'
        '<span>3️⃣ Get insights & charts</span>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# HERO AND FEATURES
# --------------------------------------------------

st.markdown(
    '<div class="hero">'
    '<h1>Turn your raw data into <span class="hero-highlight">meaningful insights.</span></h1>'
    '<p>Upload your CSV dataset and let specialized AI agents explore your data, uncover patterns, perform statistical analysis, create visualizations and prepare an evidence-backed report — all on this page.</p>'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="section-heading">'
    'Everything you need to understand your data'
    '</div>'
    '<div class="section-description">'
    'From data quality checks to meaningful business insights, '
    'all in one workspace.'
    '</div>',
    unsafe_allow_html=True,
)

features = [
    (
        "🔍",
        "Understand your data",
        "Explore structure, data types, missing values, duplicates and quality issues."
    ),
    (
        "📈",
        "Discover hidden patterns",
        "Analyze distributions, correlations, trends and relationships with charts."
    ),
    (
        "🧠",
        "Get intelligent insights",
        "Receive evidence-backed findings, statistical results and recommendations."
    ),
]

feature_cols = st.columns(3, gap="medium")

for col, feature in zip(feature_cols, features):

    with col:

        st.markdown(
            f'<div class="feature-card">'
            f'<div class="feature-icon">{feature[0]}</div>'
            f'<div class="feature-title">{html.escape(feature[1])}</div>'
            f'<div class="feature-description">{html.escape(feature[2])}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


# --------------------------------------------------
# 1. CSV UPLOAD
# --------------------------------------------------

step_section(
    1,
    "Upload your dataset",
    "Upload a CSV file below. It will be validated and previewed before analysis.",
    active=(_dataset is None),
    completed=(_dataset is not None),
)

with st.container(border=True):

    st.markdown(
        '<div class="upload-title">📁 Drop your CSV file here</div>'
        '<div class="upload-description">'
        'Choose a dataset from your device, or drag and drop it in.'
        '</div>',
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        accept_multiple_files=False,
        help="Maximum file size: 10 MB.",
        key="csv_uploader",
    )

    # Hide the "200MB per file • CSV" text safely via JS
    hide_uploader_size_hint()

    if uploaded_file is not None:

        st.caption(
            f"Selected file: {uploaded_file.name} "
            f"• {uploaded_file.size / (1024 * 1024):.2f} MB"
        )

    # Upload button directly below the upload box.
    upload_ready = st.session_state.uploaded_dataset is not None

    if upload_ready:
        upload_button_label = (
            "✓ Your file was uploaded successfully — now scroll down to see the "
            "preview of the dataset and ask your question to run the analysis agent ↓"
        )
        st.markdown(
            '<style>'
            '[data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stFileUploader"]) .stButton > button,'
            '[data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stFileUploader"]) [data-testid="stButton"] > button {'
            'background: linear-gradient(135deg, #10b981 0%, #059669 50%, #047857 100%) !important;'
            'background-size: 200% 200% !important;'
            'min-height: 78px !important;'
            'height: auto !important;'
            'white-space: normal !important;'
            'line-height: 1.45 !important;'
            'padding: 16px 24px !important;'
            'font-size: 17px !important;'
            'animation: none !important;'
            'box-shadow: 0 8px 24px -6px rgba(16, 185, 129, 0.5) !important;'
            'cursor: default !important;'
            '}'
            '[data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stFileUploader"]) .stButton > button:disabled,'
            '[data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stFileUploader"]) [data-testid="stButton"] > button:disabled {'
            'background: linear-gradient(135deg, #10b981 0%, #059669 50%, #047857 100%) !important;'
            'color: white !important;'
            'animation: none !important;'
            'box-shadow: 0 8px 24px -6px rgba(16, 185, 129, 0.5) !important;'
            'opacity: 1 !important;'
            'cursor: default !important;'
            '}'
            '</style>',
            unsafe_allow_html=True,
        )
    else:
        upload_button_label = "Click me to see the preview of the dataset"

    upload_clicked = st.button(
        upload_button_label,
        use_container_width=True,
        disabled=not backend_online or uploaded_file is None,
    )

    # Dataset requirements below the button
    st.markdown(
        '<div class="requirements">'
        '<b>Dataset requirements</b><br>'
        '✓ CSV format only<br>'
        '✓ Maximum file size: 10 MB<br>'
        '✓ Maximum rows: 7,999<br>'
        '✓ Maximum columns: 14<br>'
        '✓ At least one data row is required.'
        '</div>',
        unsafe_allow_html=True,
    )

    if upload_clicked and uploaded_file is not None:

        if uploaded_file.size > MAX_FILE_SIZE_MB * 1024 * 1024:

            st.error(
                "File exceeds the maximum allowed size of 10 MB."
            )

        else:

            try:

                file_bytes = uploaded_file.getvalue()

                with st.spinner(
                    "Uploading and validating your dataset..."
                ):

                    response = requests.post(
                        f"{BACKEND_URL}/upload",
                        files={
                            "file": (
                                uploaded_file.name,
                                file_bytes,
                                "text/csv"
                            )
                        },
                        timeout=120,
                    )

                if response.status_code == 200:

                    uploaded_data = response.json()

                    st.session_state.uploaded_dataset = uploaded_data

                    st.session_state.preview_df = pd.read_csv(
                        BytesIO(file_bytes),
                        nrows=10
                    )

                    st.session_state.analysis_result = None
                    st.session_state.analysis_error = None

                    # Clear any previous PDF when a new dataset is uploaded.
                    st.session_state.pdf_report_bytes = None
                    st.session_state.pdf_report_error = None

                    st.session_state.analysis_dataset_id = (
                        uploaded_data.get("dataset_id")
                    )

                    # Rerun to update button + stepper, then auto-scroll to preview
                    st.session_state["_scroll_target"] = "dataset-preview-anchor"
                    st.rerun()

                else:
                    st.error(response_error(response))

            except requests.ConnectionError:

                st.error(
                    "Unable to connect to the backend. "
                    "Check whether FastAPI is running."
                )

            except requests.Timeout:

                st.error(
                    "The upload request timed out. Please try again."
                )

            except Exception as error:

                st.error(
                    f"Something went wrong while uploading: {error}"
                )


# --------------------------------------------------
# 2. DATASET PREVIEW
# --------------------------------------------------

dataset = st.session_state.uploaded_dataset
preview_df = st.session_state.preview_df

if dataset is not None:

    # Anchor for auto-scroll
    st.markdown(
        '<div id="dataset-preview-anchor"></div>',
        unsafe_allow_html=True,
    )

    # Big celebration banner: Step 1 complete
    st.markdown(
        '<div class="celebration-banner">'
        '<div class="celebration-emoji">🎉</div>'
        '<div class="celebration-content">'
        '<div class="celebration-title">Step 1 complete — your dataset is ready!</div>'
        '<div class="celebration-text">Review your preview below, then scroll down to ask your first question in step 2.</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.pop("_scroll_target", None) == "dataset-preview-anchor":
        auto_scroll_to("dataset-preview-anchor")

    section(
        "Dataset preview",
        "Review the uploaded file and preview its contents."
    )

    file_name = html.escape(
        str(dataset.get("file_name", "Uploaded dataset"))
    )

    st.markdown(
        f'<div class="success-card">'
        f'<div class="success-title">'
        f'✓ Upload completed successfully'
        f'</div>'
        f'<div class="success-description">'
        f'{file_name} is validated and ready for analysis.'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    metric_cards([
        ("Total rows", f'{dataset.get("rows", 0):,}'),
        ("Total columns", f'{dataset.get("columns", 0):,}'),
        (
            "File size",
            f'{dataset.get("file_size_bytes", 0) / (1024 * 1024):.2f} MB'
        ),
    ])

    st.markdown("#### Dataset preview")

    st.caption("Showing the first 10 rows.")

    if preview_df is not None:

        st.dataframe(
            preview_df,
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("View dataset columns"):

        for number, name in enumerate(
            dataset.get("column_names", []),
            start=1
        ):
            st.write(f"{number}. {name}")


# --------------------------------------------------
# 3. ASK A QUESTION AND RUN ANALYSIS
# --------------------------------------------------

if dataset is not None:

    # Pointer to step 2
    st.markdown(
        '<div class="pointer-hint purple">'
        '<span class="pointer-emoji">✍️</span>'
        '<span>Now type your question below and click "Click me to run the AI analysis agent"</span>'
        '<span class="pointer-emoji">✍️</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    step_section(
        2,
        "Ask your question",
        "Ask a question in simple English. Be specific about the analysis you need.",
        active=(st.session_state.analysis_result is None),
        completed=(st.session_state.analysis_result is not None),
    )

    with st.form("analysis_form"):

        question = st.text_area(
            "Your analysis question",
            placeholder=(
                "Example: Analyze this dataset, identify business insights, "
                "show monthly trends and check relationships between variables."
            ),
            height=110,
            max_chars=1000,
        )

        st.caption(
            "Ask about trends, relationships, missing values, "
            "categories, outliers or statistical significance."
        )

        run_clicked = st.form_submit_button(
            "Click me to run the AI analysis agent",
            use_container_width=True,
            disabled=not backend_online,
        )

    if run_clicked:

        if len(question.strip()) < 3:

            st.session_state.analysis_error = (
                "Please enter a meaningful analysis question."
            )

        else:

            try:

                st.session_state.analysis_error = None

                # Clear the previous PDF before starting a new analysis.
                st.session_state.pdf_report_bytes = None
                st.session_state.pdf_report_error = None

                with st.spinner(
                    "Your AI agents are analyzing the dataset. "
                    "Results will appear below..."
                ):

                    response = requests.post(
                        f"{BACKEND_URL}/analyze",
                        json={
                            "dataset_id": dataset.get("dataset_id"),
                            "user_query": question.strip(),
                        },
                        timeout=300,
                    )

                if response.status_code == 200:

                    st.session_state.analysis_result = response.json()

                    st.session_state.analysis_dataset_id = (
                        dataset.get("dataset_id")
                    )

                    # Rerun so stepper/section states update, then auto-scroll to results
                    st.session_state["_show_analysis_success"] = True
                    st.session_state["_scroll_target"] = "analysis-results-anchor"
                    st.rerun()

                else:

                    st.session_state.analysis_error = response_error(
                        response
                    )

                    st.session_state.analysis_result = None

            except requests.ConnectionError:

                st.session_state.analysis_error = (
                    "Unable to connect to the backend. Check FastAPI."
                )

                st.session_state.analysis_result = None

            except requests.Timeout:

                st.session_state.analysis_error = (
                    "The analysis request timed out. Try a simpler question."
                )

                st.session_state.analysis_result = None

            except Exception as error:

                st.session_state.analysis_error = str(error)

                st.session_state.analysis_result = None

    if st.session_state.analysis_error:

        st.error(
            f"Analysis could not be completed: "
            f"{st.session_state.analysis_error}"
        )


# --------------------------------------------------
# 4. ALL RESULTS ON THIS SAME PAGE
# --------------------------------------------------

result = st.session_state.analysis_result

if result is not None:

    # Anchor for auto-scroll to results
    st.markdown(
        '<div id="analysis-results-anchor"></div>',
        unsafe_allow_html=True,
    )

    if st.session_state.pop("_show_analysis_success", False):
        st.success("Analysis completed successfully!")

    # Big celebration banner: Step 2 complete
    st.markdown(
        '<div class="celebration-banner">'
        '<div class="celebration-emoji">✨</div>'
        '<div class="celebration-content">'
        '<div class="celebration-title">Step 2 complete — analysis finished!</div>'
        '<div class="celebration-text">Your insights, charts and recommendations are ready below. Explore them!</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.pop("_scroll_target", None) == "analysis-results-anchor":
        auto_scroll_to("analysis-results-anchor")

    step_section(
        3,
        "Your analysis results",
        "Your important findings, charts and recommendations.",
        active=True,
        completed=False,
    )

    execution = result.get("execution", {})
    status = execution.get("status", "unknown")

    if status == "completed":

        st.success(
            "All requested analysis steps completed."
        )

    elif status == "partial_success":

        st.warning(
            "The analysis partially completed. "
            "Some requested operations may not have finished."
        )

    else:

        st.info(f"Execution status: {status}")

    # Executive summary
    section(
        "Executive summary",
        "A concise overview of the analysis."
    )

    with st.container(border=True):

        st.write(
            result.get(
                "summary",
                "No summary available."
            )
        )

    # Dataset overview
    section(
        "Dataset overview",
        "Understand the structure of your uploaded data."
    )

    display_profile(
        result.get("dataset_profile", {})
    )

    # Optional execution details
    with st.expander("View analysis execution details"):

        left, right = st.columns(2)

        with left:

            st.markdown("**Requested agents**")

            st.write(
                execution.get("requested_agents", [])
            )

        with right:

            st.markdown("**Completed agents**")

            st.write(
                execution.get("completed_agents", [])
            )

        if execution.get("analysis_plan"):

            st.markdown("**Analysis plan**")

            st.write(
                execution["analysis_plan"]
            )

        if execution.get("errors"):

            st.warning(
                "Some execution errors were reported."
            )

            st.write(
                execution["errors"]
            )

    # Data quality
    st.markdown("---")

    section(
        "Data quality",
        "Only issues that may need your attention are shown."
    )

    display_quality(
        result.get("data_quality", {})
    )

    # EDA
    st.markdown("---")

    eda = result.get("eda_results", {})

    section(
        "Data visualizations",
        "The most useful charts generated from your dataset."
    )

    display_charts(
        eda.get("charts", {}),
        eda.get("status", "unknown")
    )

    section(
        "Key data patterns",
        "Important numerical summaries, categories and relationships."
    )

    display_eda(
        eda,
        result.get("dataset_profile", {})
    )

    # Statistical analysis
    st.markdown("---")

    section(
        "Statistical findings",
        "Results of relevant statistical tests."
    )

    display_statistical_analysis(
        result.get("statistical_analysis", {})
    )

    # Insights
    st.markdown("---")

    section(
        "Key insights",
        "Important findings supported by your dataset."
    )

    display_insights(
        result.get("key_insights", [])
    )

    # Recommendations
    st.markdown("---")

    section(
        "Recommendations",
        "Practical next steps based on the analysis."
    )

    display_recommendations(
        result.get("recommendations", [])
    )

    # Limitations
    limitations = result.get("limitations", [])

    if limitations:

        section(
            "Limitations and cautions",
            "Points to consider when interpreting the results."
        )

        for limitation in limitations[:8]:
            st.write(f"• {limitation}")

    # --------------------------------------------------
    # PDF REPORT DOWNLOAD
    # --------------------------------------------------

    st.markdown("---")

    section(
        "Download your analysis report",
        "Generate and download your complete analysis as a PDF."
    )

    report_id = result.get("report_id")

    if not report_id:

        st.info(
            "PDF report is unavailable because the backend did not "
            "return a report ID. Please run the analysis again."
        )

    else:

        if st.button(
            "Prepare PDF Report ↓",
            use_container_width=True,
            key="prepare_pdf_report"
        ):

            try:

                st.session_state.pdf_report_error = None
                st.session_state.pdf_report_bytes = None

                with st.spinner("Preparing your PDF report..."):

                    pdf_response = requests.get(
                        f"{BACKEND_URL}/reports/{report_id}/download",
                        timeout=120
                    )

                if pdf_response.status_code == 200:

                    content_type = pdf_response.headers.get(
                        "content-type", ""
                    ).lower()

                    if "application/pdf" not in content_type:

                        st.session_state.pdf_report_error = (
                            "The server did not return a valid PDF file."
                        )

                    else:

                        st.session_state.pdf_report_bytes = (
                            pdf_response.content
                        )

                        report_data = result.get("report_data", {}) or {}

                        dataset_filename = os.path.basename(
                            str(
                                report_data.get(
                                    "dataset_name",
                                    dataset.get("file_name", "analysis")
                                )
                            )
                        )

                        dataset_stem = os.path.splitext(
                            dataset_filename
                        )[0] or "analysis"

                        st.session_state.pdf_report_filename = (
                            f"{dataset_stem}_analysis_report.pdf"
                        )

                else:

                    st.session_state.pdf_report_error = (
                        response_error(pdf_response)
                    )

            except requests.Timeout:

                st.session_state.pdf_report_error = (
                    "PDF generation timed out. Please try again."
                )

            except requests.RequestException as error:

                st.session_state.pdf_report_error = (
                    f"Unable to connect to the report service: {error}"
                )

            except Exception as error:

                st.session_state.pdf_report_error = str(error)

        if st.session_state.pdf_report_error:

            st.error(st.session_state.pdf_report_error)

        if st.session_state.pdf_report_bytes:

            st.download_button(
                label="Download PDF Report",
                data=st.session_state.pdf_report_bytes,
                file_name=st.session_state.pdf_report_filename,
                mime="application/pdf",
                use_container_width=True,
                key="download_pdf_report"
            )

            st.success("Your PDF report is ready to download!")

    # Optional report preview
    with st.expander("View report preview"):

        display_report(
            result.get("report_data", {})
        )

    # Optional JSON export
    with st.expander("Export detailed analysis"):

        st.download_button(
            "Download detailed analysis (JSON)",
            data=json.dumps(
                result,
                indent=2,
                ensure_ascii=False,
                default=str,
            ),
            file_name="insightflow_analysis.json",
            mime="application/json",
            use_container_width=True,
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown(
    '<div class="footer">'
    '<b>InsightFlow</b> · Autonomous AI Data Analyst<br>'
    'Built with Python, LangGraph, FastAPI, Streamlit and Google Gemini.'
    '</div>',
    unsafe_allow_html=True,
)

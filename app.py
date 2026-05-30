import os
import tempfile
import threading

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import streamlit as st
from PIL import Image

from src.pipeline import ForensicsPipeline
from src.report import ForensicReportGenerator
from src.forensics.heatmap_utils import colorize_heatmap, finalize_heatmap
from src.benchmark import (
    BenchmarkRunner,
    collect_test_samples,
    MODULE_DISPLAY_NAMES,
    MODULE_NAMES,
)


st.set_page_config(
    page_title="Image Tampering Forensics",
    layout="wide",
    page_icon="🔍",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    * { font-family: 'Segoe UI', sans-serif; }
    .stApp { background: linear-gradient(135deg, #0a0e1a 0%, #0f1422 50%, #0a0e1a 100%); }
    .metric-card {
        background: linear-gradient(135deg, rgba(18, 24, 38, 0.95), rgba(13, 18, 30, 0.95));
        border-radius: 18px;
        padding: 1.2rem;
        text-align: center;
        border: 1px solid rgba(0, 212, 255, 0.18);
        margin-bottom: 1rem;
    }
    .metric-label {
        color: #8e9aaf;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 0.5rem;
    }
    .metric-value {
        font-size: 2.4rem;
        font-weight: 700;
        line-height: 1;
    }
    .badge-fake, .badge-real, .badge-suspicious {
        display: inline-block;
        padding: 0.5rem 1.4rem;
        border-radius: 40px;
        font-weight: 600;
        font-size: 1rem;
    }
    .badge-fake { background: rgba(255, 71, 87, 0.15); border: 1px solid #ff4757; color: #ff6b81; }
    .badge-real { background: rgba(0, 255, 136, 0.15); border: 1px solid #00ff88; color: #00ff88; }
    .badge-suspicious { background: rgba(255, 193, 7, 0.15); border: 1px solid #ffc107; color: #ffd44d; }
    .provenance-card {
        border-radius: 14px;
        padding: 1rem 1.2rem;
        margin: 1rem 0;
        border: 1px solid rgba(255,255,255,0.08);
        background: rgba(18, 24, 38, 0.7);
    }
    .provenance-card .prov-label {
        font-size: 1.3rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }
    .provenance-card .prov-sub {
        font-size: 0.82rem;
        color: #8e9aaf;
        margin-bottom: 0.6rem;
    }
    .provenance-card .prov-bar-bg {
        background: rgba(255,255,255,0.08);
        border-radius: 99px;
        height: 8px;
        width: 100%;
        margin-bottom: 0.7rem;
    }
    .provenance-card .prov-bar-fill {
        border-radius: 99px;
        height: 8px;
    }
    .provenance-evidence li {
        font-size: 0.82rem;
        color: #a0aabb;
        margin-bottom: 0.2rem;
    }
    .model-fingerprint-card {
        background: rgba(10, 14, 26, 0.6);
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        margin-top: 0.9rem;
        border: 1px solid rgba(255,255,255,0.07);
    }
    .model-fingerprint-card .mf-title {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        color: #8e9aaf;
        margin-bottom: 0.4rem;
    }
    .model-fingerprint-card .mf-label {
        font-size: 1.1rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .model-fingerprint-card .mf-desc {
        font-size: 0.78rem;
        color: #8e9aaf;
        margin-bottom: 0.55rem;
    }
    .model-fingerprint-card .mf-bar-bg {
        background: rgba(255,255,255,0.08);
        border-radius: 99px;
        height: 6px;
        width: 100%;
        margin-bottom: 0.55rem;
    }
    .model-fingerprint-card .mf-bar-fill {
        border-radius: 99px;
        height: 6px;
    }
    .mf-signals li {
        font-size: 0.78rem;
        color: #a0aabb;
        margin-bottom: 0.18rem;
    }
    .mf-candidates {
        font-size: 0.74rem;
        color: #6b7688;
        margin-top: 0.4rem;
    }
    .info-box {
        background: rgba(0, 212, 255, 0.05);
        border-left: 3px solid #00d4ff;
        border-radius: 12px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .module-card {
        background: rgba(18, 24, 38, 0.6);
        border-radius: 14px;
        padding: 0.8rem;
        margin: 0.5rem 0;
        border: 1px solid rgba(0, 212, 255, 0.10);
    }
    h1, h2, h3, h4, h5, h6, p, li, span { color: #e0e6ed; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def get_pipeline():
    return ForensicsPipeline()


def _warmup_all():
    try:
        get_pipeline()
    except Exception:
        pass


if "_warmup_started" not in st.session_state:
    st.session_state["_warmup_started"] = True
    threading.Thread(target=_warmup_all, daemon=True).start()


def _save_upload_to_temp(uploaded_file) -> str:
    _, ext = os.path.splitext(uploaded_file.name)
    if not ext:
        ext = ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_file:
        temp_file.write(uploaded_file.getvalue())
        return temp_file.name


def _render_metric_card(label: str, value: str, color: str):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value" style="color: {color};">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_structured_details(title: str, details_str: str):
    st.write(f"**{title}**")
    details_str = str(details_str)
    if not details_str or details_str in ("No details available.", "Normalization details unavailable.", "Calibration details unavailable."):
        st.write("No details available.")
        return

    # Replace pipe separators with newlines
    details_str = details_str.replace(" | ", "\n")
    lines = [line.strip() for line in details_str.split("\n") if line.strip()]
    formatted_lines = [line if line.startswith("-") else f"- {line}" for line in lines]
    st.markdown("\n".join(formatted_lines))


def _format_metadata_value(value) -> str:
    if isinstance(value, bytes):
        return value[:200].hex()
    if isinstance(value, (dict, list, tuple)):
        return str(value)
    return str(value)


def _render_exiftool_metadata(result: dict):
    exiftool_data = result.get("exiftool_data") or {}
    raw_metadata = exiftool_data.get("_raw") if isinstance(exiftool_data, dict) else None

    if not raw_metadata:
        st.info("No ExifTool metadata was extracted.")
        return

    summary = result.get("exiftool_summary") or {}
    groups = summary.get("groups") or []
    tag_count = summary.get("tag_count", len(raw_metadata))

    st.write("**Extracted ExifTool Metadata:**")
    st.caption(
        f"{tag_count} tag{'s' if tag_count != 1 else ''}"
        + (f" across {', '.join(groups)}" if groups else "")
    )

    rows = []
    for key, value in raw_metadata.items():
        key_text = str(key)
        if ":" in key_text:
            group, tag = key_text.split(":", 1)
        else:
            group, tag = "", key_text
        rows.append(
            {
                "Group": group,
                "Tag": tag,
                "Value": _format_metadata_value(value),
            }
        )

    st.dataframe(rows, use_container_width=True, hide_index=True)


def _display_stage_result(title: str, result: dict, suspicious_threshold: float, fake_threshold: float):
    score = float(result.get("confidence", 0.0))
    color = "#ff6b81" if score >= fake_threshold else "#00ff88" if score < suspicious_threshold else "#ffd44d"
    _render_metric_card(title, f"{score * 100:.2f}%", color)

    img_feature = None
    img_feature_name = ""
    if result.get("spectrum_image") is not None:
        img_feature = result["spectrum_image"]
        img_feature_name = "Spectrum Analysis"
    elif result.get("ela_image") is not None:
        img_feature = result["ela_image"]
        img_feature_name = "ELA Analysis"

    has_hm = result.get("heatmap") is not None

    if img_feature is not None or has_hm:
        cols = st.columns(2)
        
        with cols[0]:
            if img_feature is not None:
                st.write(f"**{img_feature_name}**")
                st.image(cv2.cvtColor(img_feature, cv2.COLOR_BGR2RGB), use_container_width=True)
            elif has_hm:
                st.write("**Heatmap**")
                hm_norm = finalize_heatmap(np.asarray(result["heatmap"], dtype=np.float32), blur_ratio=0.008)
                hm_col = colorize_heatmap(hm_norm)
                st.image(cv2.cvtColor(hm_col, cv2.COLOR_BGR2RGB), use_container_width=True)

        with cols[1]:
            if img_feature is not None and has_hm:
                st.write("**Heatmap**")
                hm_norm = finalize_heatmap(np.asarray(result["heatmap"], dtype=np.float32), blur_ratio=0.008)
                hm_col = colorize_heatmap(hm_norm)
                st.image(cv2.cvtColor(hm_col, cv2.COLOR_BGR2RGB), use_container_width=True)

    _render_structured_details("Details:", result.get("details", "No details available."))
    if title == "Metadata Analysis":
        _render_exiftool_metadata(result)


def _display_single_results(results, fusion_result, report_md, report_pdf, filename, suspicious_threshold, fake_threshold, pipeline_stages, provenance):
    st.markdown("## Analysis Results")

    confidence = float(fusion_result.get("final_score", 0.0))
    calibration = fusion_result.get("calibration", {})
    explainability = fusion_result.get("explainability", {})

    if confidence >= fake_threshold:
        verdict = "FAKE / AI-GENERATED"
        badge_class = "badge-fake"
    elif confidence >= suspicious_threshold:
        verdict = "SUSPICIOUS"
        badge_class = "badge-suspicious"
    else:
        verdict = "REAL / AUTHENTIC"
        badge_class = "badge-real"

    st.markdown(
        f"""
        <div style="text-align: center; margin: 1.5rem 0;">
            <span class="{badge_class}">VERDICT: {verdict}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Source Attribution Card ──────────────────────────────────────────
    prov_label   = provenance.get("label", "unknown")
    prov_display = provenance.get("display", "Unknown")
    prov_icon    = provenance.get("icon", "❓")
    prov_conf    = float(provenance.get("confidence", 0.0))
    prov_color   = provenance.get("color", "#8e9aaf")
    prov_desc    = provenance.get("description", "")
    prov_evidence = provenance.get("evidence", [])
    prov_votes   = provenance.get("votes", {})

    bar_pct = int(prov_conf * 100)
    evidence_html = "".join(
        f"<li>{e}</li>" for e in prov_evidence
    ) if prov_evidence else "<li>No specific evidence collected.</li>"

    votes_pills = " &nbsp; ".join(
        f'<span style="color:{_vote_color(k)};font-size:0.78rem;">{_vote_icon(k)} {k.replace("_"," ").title()} {v*100:.0f}%</span>'
        for k, v in sorted(prov_votes.items(), key=lambda x: -x[1])
    )

    st.markdown(
        f"""
        <div class="provenance-card" style="border-left: 4px solid {prov_color};">
            <div class="prov-label" style="color:{prov_color};">{prov_icon} {prov_display}</div>
            <div class="prov-sub">{prov_desc} &nbsp;|&nbsp; Attribution confidence: <strong>{prov_conf*100:.0f}%</strong></div>
            <div class="prov-bar-bg"><div class="prov-bar-fill" style="width:{bar_pct}%;background:{prov_color};"></div></div>
            <div style="margin-bottom:0.5rem;">{votes_pills}</div>
            <ul class="provenance-evidence">{evidence_html}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Model Fingerprint Sub-Card ─────────────────────────────────────
    mf = provenance.get("model_fingerprint") or {}
    mf_family = mf.get("model_family", "n/a")
    if mf_family not in ("n/a", "", None):
        mf_display  = mf.get("model_display", "Unknown")
        mf_icon     = mf.get("model_icon", "🤖")
        mf_color    = mf.get("model_color", "#8e9aaf")
        mf_conf     = float(mf.get("model_confidence", 0.0))
        mf_desc     = mf.get("model_description", "")
        mf_uncertain = bool(mf.get("model_uncertain", True))
        mf_signals  = mf.get("matching_signals", [])
        mf_cands    = mf.get("candidates", [])

        mf_bar_pct  = int(mf_conf * 100)
        mf_conf_label = f"{mf_conf*100:.0f}%" + (" — Low confidence" if mf_uncertain else "")

        signals_html = "".join(
            f"<li>• {s}</li>" for s in mf_signals
        ) if mf_signals else "<li>No specific model signals found.</li>"

        # Runner-up candidates (skip winner itself)
        runners = [
            c for c in mf_cands[1:3]
            if c.get("score", 0) > 0.05
        ]
        runners_html = ""
        if runners:
            parts = ", ".join(
                f"{c['display']} ({c['score']*100:.0f}%)"
                for c in runners
            )
            runners_html = f"<div class='mf-candidates'>Alt. candidates: {parts}</div>"

        uncertain_badge = (
            "<span style='font-size:0.7rem;color:#ffd44d;margin-left:0.4rem;'"
            ">(Uncertain)</span>"
            if mf_uncertain else ""
        )

        st.markdown(
            f"""
            <div class="model-fingerprint-card">
                <div class="mf-title">🔎 Estimated AI Model</div>
                <div class="mf-label" style="color:{mf_color};">{mf_icon} {mf_display}{uncertain_badge}</div>
                <div class="mf-desc">{mf_desc}</div>
                <div style="font-size:0.75rem;color:#8e9aaf;margin-bottom:0.3rem;">Model confidence: <strong style='color:#e0e6ed;'>{mf_conf_label}</strong></div>
                <div class="mf-bar-bg"><div class="mf-bar-fill" style="width:{mf_bar_pct}%;background:{mf_color};"></div></div>
                <ul class="mf-signals">{signals_html}</ul>
                {runners_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    left, right = st.columns([1, 1.5])
    with left:
        _render_metric_card("Final AI Probability", f"{confidence * 100:.1f}%", "#00d4ff")
        
        with st.expander("Advanced Analytics & Interpretation", expanded=False):
            _render_metric_card("Raw Fusion", f"{float(calibration.get('raw_score', fusion_result.get('raw_score', 0.0))) * 100:.1f}%", "#ffd44d")
            _render_metric_card("Reliability", f"{float(calibration.get('reliability', fusion_result.get('agreement', 0.0))) * 100:.1f}%", "#00ff88")

            st.markdown(
                f"""
                <div class="info-box">
                    <strong>Score Interpretation</strong><br>
                    0% - {suspicious_threshold * 100:.0f}% -> Likely Real<br>
                    {suspicious_threshold * 100:.0f}% - {fake_threshold * 100:.0f}% -> Suspicious<br>
                    {fake_threshold * 100:.0f}% - 100% -> Likely Fake / AI
                </div>
                """,
                unsafe_allow_html=True,
            )

    with right:
        st.write("**Explainability Heatmap**")
        if fusion_result.get("fused_heatmap") is not None:
            hm_cols = st.columns([1.5, 1])
            with hm_cols[0]:
                st.image(
                    cv2.cvtColor(fusion_result["fused_heatmap"], cv2.COLOR_BGR2RGB),
                    caption="Hot colors indicate regions contributing most to the final score.",
                    use_container_width=True,
                )
        else:
            st.info("Heatmap not available for this analysis.")

    with st.expander("Detailed Analysis Stages", expanded=False):
        tabs = st.tabs([
            "Normalization",
            "Metadata",
            "Frequency",
            "Noise",
            "Compression",
            "Deep Model",
            "Face",
            "Patch",
            "CFA",
            "Fusion Process",
        ])

        with tabs[0]:
            normalization = pipeline_stages.get("normalization", {})
            _render_structured_details("Normalization Details:", normalization.get("details", "Normalization details unavailable."))
            
            size_details = f"Original size: {normalization.get('original_size', ('?', '?'))} | Normalized size: {normalization.get('normalized_size', ('?', '?'))}"
            _render_structured_details("Size Information:", size_details)

        stage_config = [
            ("metadata", "Metadata Analysis"),
            ("frequency", "Frequency (FFT/DCT)"),
            ("noise", "Noise (PRNU)"),
            ("compression", "Compression (ELA/Benford)"),
            ("deep_model", "Deep Model (ViT)"),
            ("face_consistency", "Face Consistency"),
            ("patch_analysis", "Patch Analysis"),
            ("cfa", "CFA Analysis"),
        ]

        for idx, (key, title) in enumerate(stage_config, start=1):
            with tabs[idx]:
                result = results.get(key)
                if result:
                    _display_stage_result(title, result, suspicious_threshold, fake_threshold)
                else:
                    st.info(f"{title} did not run.")

        with tabs[9]:
            st.write("**Fusion Score:**", f"{float(fusion_result.get('raw_score', 0.0)) * 100:.2f}%")
            _render_structured_details("Calibration:", calibration.get("details", "Calibration details unavailable."))
            st.write("**Explainability:**", explainability.get("summary", "Explainability summary unavailable."))
            for line in explainability.get("evidence_lines", []):
                st.write(f"- {line}")

    st.markdown("## Forensic Report")
    with st.expander("View Full Report", expanded=False):
        st.markdown(report_md)

    st.download_button(
        "Download PDF Report",
        data=report_pdf,
        file_name=f"forensic_report_{filename}.pdf",
        mime="application/pdf",
        use_container_width=True,
    )


def _vote_color(label: str) -> str:
    """Return the hex colour for a provenance label."""
    colors = {
        "real_camera": "#00ff88",
        "diffusion": "#ff6b81",
        "gan": "#ff9f43",
        "edited": "#ffc107",
        "unknown": "#8e9aaf",
    }
    return colors.get(label, "#8e9aaf")


def _vote_icon(label: str) -> str:
    """Return an emoji for a provenance label."""
    icons = {
        "real_camera": "📷",
        "diffusion": "🎨",
        "gan": "🤖",
        "edited": "✂️",
        "unknown": "❓",
    }
    return icons.get(label, "❓")


# ════════════════════════════════════════════════════════════════════════
# Performance Metrics Page — chart helpers
# ════════════════════════════════════════════════════════════════════════

_DARK_BG   = "#0a0e1a"
_CARD_BG   = "#12182680"
_CYAN      = "#00d4ff"
_GREEN     = "#00ff88"
_RED       = "#ff4757"
_YELLOW    = "#ffd44d"
_TEXT      = "#e0e6ed"
_SUBTEXT   = "#8e9aaf"

_MPL_STYLE = {
    "figure.facecolor":  _DARK_BG,
    "axes.facecolor":    "#0d1220",
    "axes.edgecolor":    "#1e2a40",
    "axes.labelcolor":   _TEXT,
    "axes.titlecolor":   _TEXT,
    "xtick.color":       _SUBTEXT,
    "ytick.color":       _SUBTEXT,
    "text.color":        _TEXT,
    "grid.color":        "#1e2a40",
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
}


def _apply_style(ax):
    for key, val in _MPL_STYLE.items():
        try:
            plt.rcParams[key] = val
        except Exception:
            pass
    ax.set_facecolor(_MPL_STYLE["axes.facecolor"])
    ax.tick_params(colors=_SUBTEXT)
    ax.grid(True, color=_MPL_STYLE["grid.color"],
            linestyle="--", alpha=0.5)
    for spine in ax.spines.values():
        spine.set_edgecolor(_MPL_STYLE["axes.edgecolor"])


def _fig(w=7, h=4):
    fig, ax = plt.subplots(figsize=(w, h),
                           facecolor=_MPL_STYLE["figure.facecolor"])
    _apply_style(ax)
    return fig, ax


def _plot_confusion_matrix(tp, tn, fp, fn):
    mat  = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots(figsize=(5, 4),
                           facecolor=_MPL_STYLE["figure.facecolor"])
    _apply_style(ax)
    im = ax.imshow(mat, cmap="Blues", vmin=0)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: Real", "Pred: Fake"], color=_TEXT)
    ax.set_yticklabels(["Act: Real", "Act: Fake"], color=_TEXT)
    ax.set_title("Confusion Matrix", color=_TEXT, fontsize=13, pad=12)
    total = max(tp + tn + fp + fn, 1)
    labels = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            v = mat[i, j]
            ax.text(j, i, f"{labels[i][j]}\n{v}\n({v/total*100:.1f}%)",
                    ha="center", va="center", fontsize=11,
                    color="white" if v > mat.max() * 0.6 else _TEXT,
                    fontweight="bold")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig


def _plot_roc(fpr, tpr, auc_roc):
    fig, ax = _fig(6, 4.5)
    ax.fill_between(fpr, tpr, alpha=0.15, color=_CYAN)
    ax.plot(fpr, tpr, color=_CYAN, lw=2,
            label=f"ROC (AUC = {auc_roc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color=_SUBTEXT, lw=1, label="Random")
    ax.set_xlabel("False Positive Rate", color=_TEXT)
    ax.set_ylabel("True Positive Rate", color=_TEXT)
    ax.set_title("ROC Curve", color=_TEXT, fontsize=13)
    ax.legend(facecolor=_CARD_BG, edgecolor=_CYAN, labelcolor=_TEXT)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    fig.tight_layout()
    return fig


def _plot_pr(pr_precision, pr_recall, avg_precision):
    fig, ax = _fig(6, 4.5)
    ax.fill_between(pr_recall, pr_precision, alpha=0.15, color=_GREEN)
    ax.plot(pr_recall, pr_precision, color=_GREEN, lw=2,
            label=f"PR (AP = {avg_precision:.3f})")
    ax.set_xlabel("Recall", color=_TEXT)
    ax.set_ylabel("Precision", color=_TEXT)
    ax.set_title("Precision-Recall Curve", color=_TEXT, fontsize=13)
    ax.legend(facecolor=_CARD_BG, edgecolor=_GREEN, labelcolor=_TEXT)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    fig.tight_layout()
    return fig


def _plot_module_accuracy(module_accuracy):
    mods  = [MODULE_DISPLAY_NAMES.get(m, m) for m in MODULE_NAMES]
    accs  = [module_accuracy.get(m, 0.0) * 100 for m in MODULE_NAMES]
    colors = [_GREEN if a >= 70 else _YELLOW if a >= 50 else _RED for a in accs]
    fig, ax = _fig(8, 4)
    bars = ax.barh(mods, accs, color=colors, edgecolor="none", height=0.6)
    ax.set_xlabel("Accuracy (%)", color=_TEXT)
    ax.set_title("Per-Module Accuracy", color=_TEXT, fontsize=13)
    ax.set_xlim(0, 105)
    for bar, val in zip(bars, accs):
        ax.text(val + 1, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", color=_TEXT, fontsize=9)
    fig.tight_layout()
    return fig


def _plot_score_distribution(real_scores, fake_scores):
    fig, ax = _fig(7, 4)
    bins = np.linspace(0, 1, 26)
    ax.hist(real_scores, bins=bins, color=_GREEN, alpha=0.65,
            label=f"Real ({len(real_scores)})", edgecolor="none")
    ax.hist(fake_scores, bins=bins, color=_RED,   alpha=0.65,
            label=f"Fake ({len(fake_scores)})", edgecolor="none")
    ax.set_xlabel("Confidence Score (AI probability)", color=_TEXT)
    ax.set_ylabel("Count", color=_TEXT)
    ax.set_title("Score Distribution — Real vs Fake", color=_TEXT, fontsize=13)
    ax.legend(facecolor=_CARD_BG, edgecolor=_CYAN, labelcolor=_TEXT)
    ax.set_xlim(0, 1)
    fig.tight_layout()
    return fig


def _plot_timing(avg_time_ms, median_time_ms, p95_time_ms):
    labels = ["Average", "Median", "95th percentile"]
    values = [avg_time_ms, median_time_ms, p95_time_ms]
    colors = [_CYAN, _GREEN, _YELLOW]
    fig, ax = _fig(5, 3.5)
    bars = ax.bar(labels, values, color=colors, edgecolor="none", width=0.5)
    ax.set_ylabel("Time (ms)", color=_TEXT)
    ax.set_title("Inference Timing per Image", color=_TEXT, fontsize=13)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 10,
                f"{val:.0f} ms", ha="center", color=_TEXT, fontsize=10)
    fig.tight_layout()
    return fig


def _plot_calibration(mean_predicted, fraction_pos):
    fig, ax = _fig(5, 4)
    if mean_predicted:
        ax.plot(mean_predicted, fraction_pos, "o-",
                color=_CYAN, lw=2, ms=6, label="Model")
    ax.plot([0, 1], [0, 1], "--", color=_SUBTEXT, lw=1, label="Perfect")
    ax.set_xlabel("Mean Predicted Score", color=_TEXT)
    ax.set_ylabel("Fraction of Positives", color=_TEXT)
    ax.set_title("Calibration (Reliability Diagram)", color=_TEXT, fontsize=13)
    ax.legend(facecolor=_CARD_BG, edgecolor=_CYAN, labelcolor=_TEXT)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout()
    return fig


def _metric_card_html(label, value, color=_CYAN, sub=""):
    sub_html = f"<div style='font-size:0.75rem;color:{_SUBTEXT};margin-top:0.2rem'>{sub}</div>" if sub else ""
    return f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value" style="color:{color};">{value}</div>
        {sub_html}
    </div>"""


def _run_metrics_page():
    """Full Performance Metrics benchmarking page."""
    st.markdown(
        """
        <div style="text-align:center;padding:1.5rem 0 0.5rem;">
            <h2>📊 Performance Metrics</h2>
            <p style="color:#8e9aaf;">
            Batch evaluation of the forensic pipeline on the test dataset.
            Generates accuracy, efficiency, and calibration charts.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    dataset_dir = "Dataset/test"
    has_dataset = (
        os.path.isdir(os.path.join(dataset_dir, "real")) and
        os.path.isdir(os.path.join(dataset_dir, "fake"))
    )

    if not has_dataset:
        st.error(
            "Test dataset not found at `Dataset/test/real` and `Dataset/test/fake`. "
            "Please ensure the dataset folder is present."
        )
        return

    # ── Config ──────────────────────────────────────────────────────────
    with st.expander("⚙️ Benchmark Configuration", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            n_per_class = st.slider(
                "Images per class (real / fake)",
                min_value=5, max_value=200, value=25, step=5,
                help="Total images = 2 × this value. More = slower but more accurate.",
            )
            decision_threshold = st.slider(
                "Decision Threshold",
                min_value=0.10, max_value=0.90, value=0.50, step=0.05,
                help="Score ≥ threshold → predicted Fake.",
            )
        with col2:
            seed = st.number_input("Random seed", value=42, step=1,
                                   help="Controls which images are sampled.")
            st.markdown(
                f"""<div class="info-box" style="margin-top:0.5rem;">
                <strong>Estimated time:</strong> ~{n_per_class*2*8//60}–{n_per_class*2*15//60} min
                depending on GPU/CPU speed.<br>
                <strong>Total images:</strong> {n_per_class*2}
                ({n_per_class} real + {n_per_class} fake)
                </div>""",
                unsafe_allow_html=True,
            )

    run_btn = st.button(
        "▶ Run Benchmark", type="primary", use_container_width=True,
        key="run_benchmark_btn",
    )

    # ── Cache key — rerun only when config changes ───────────────────────
    cache_key = f"bm_{n_per_class}_{decision_threshold}_{seed}"
    cached    = st.session_state.get("benchmark_result_key")
    result    = st.session_state.get("benchmark_result")

    if run_btn or (result is not None and cached == cache_key):
        if run_btn or cached != cache_key:
            # Collect samples
            samples = collect_test_samples(
                dataset_dir,
                max_per_class=n_per_class,
                seed=int(seed),
            )
            if not samples:
                st.error("No images found in the test dataset folders.")
                return

            runner = BenchmarkRunner(threshold=decision_threshold)

            prog_bar   = st.progress(0)
            status_txt = st.empty()

            def _cb(done, total, fname):
                pct = int(done / total * 100)
                prog_bar.progress(pct)
                status_txt.markdown(
                    f"Analysed **{done}/{total}** — `{fname}`"
                )

            with st.spinner("Running forensic pipeline on test images…"):
                result = runner.run(samples, progress_callback=_cb)

            prog_bar.progress(100)
            status_txt.markdown(
                f"✅ Benchmark complete — {result.n_total} images "
                f"({result.n_errors} errors)."
            )

            st.session_state["benchmark_result"]     = result
            st.session_state["benchmark_result_key"] = cache_key

        # ── Dashboard ────────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("### 📈 Summary Metrics")

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            st.markdown(
                _metric_card_html("Accuracy", f"{result.accuracy*100:.1f}%",
                                  color=_GREEN if result.accuracy >= 0.7 else _YELLOW),
                unsafe_allow_html=True)
        with c2:
            st.markdown(
                _metric_card_html("Precision", f"{result.precision*100:.1f}%",
                                  color=_CYAN),
                unsafe_allow_html=True)
        with c3:
            st.markdown(
                _metric_card_html("Recall", f"{result.recall*100:.1f}%",
                                  color=_CYAN),
                unsafe_allow_html=True)
        with c4:
            st.markdown(
                _metric_card_html("F1-Score", f"{result.f1*100:.1f}%",
                                  color=_CYAN),
                unsafe_allow_html=True)
        with c5:
            st.markdown(
                _metric_card_html("AUC-ROC", f"{result.auc_roc:.3f}",
                                  color=_YELLOW,
                                  sub=f"Avg time {result.avg_time_ms:.0f} ms"),
                unsafe_allow_html=True)

        # ── Row 1: Confusion matrix + ROC ───────────────────────────────
        st.markdown("### 🔬 Accuracy Analysis")
        r1c1, r1c2, r1c3 = st.columns([1, 1, 1])

        with r1c1:
            st.pyplot(
                _plot_confusion_matrix(
                    result.tp, result.tn, result.fp, result.fn),
                use_container_width=True,
            )

        with r1c2:
            if result.fpr:
                st.pyplot(
                    _plot_roc(result.fpr, result.tpr, result.auc_roc),
                    use_container_width=True,
                )

        with r1c3:
            if result.pr_precision:
                st.pyplot(
                    _plot_pr(result.pr_precision, result.pr_recall,
                             result.avg_precision),
                    use_container_width=True,
                )

        # ── Row 2: Per-module accuracy + score distribution ─────────────
        st.markdown("### 🧩 Module Breakdown")
        r2c1, r2c2 = st.columns([1.3, 1])

        with r2c1:
            st.pyplot(
                _plot_module_accuracy(result.module_accuracy),
                use_container_width=True,
            )

        with r2c2:
            if result.real_scores or result.fake_scores:
                st.pyplot(
                    _plot_score_distribution(
                        result.real_scores, result.fake_scores),
                    use_container_width=True,
                )

        # ── Row 3: Timing + Calibration ─────────────────────────────────
        st.markdown("### ⚡ Efficiency & Calibration")
        r3c1, r3c2 = st.columns(2)

        with r3c1:
            st.pyplot(
                _plot_timing(
                    result.avg_time_ms,
                    result.median_time_ms,
                    result.p95_time_ms,
                ),
                use_container_width=True,
            )

        with r3c2:
            if result.calib_mean_predicted:
                st.pyplot(
                    _plot_calibration(
                        result.calib_mean_predicted,
                        result.calib_fraction_pos,
                    ),
                    use_container_width=True,
                )

        # ── Detailed results table ───────────────────────────────────────
        st.markdown("### 📋 Detailed Results Table")
        with st.expander("View per-image results", expanded=False):
            table_rows = []
            for r in result.image_results:
                row = {
                    "Image":      os.path.basename(r.path),
                    "Label":      "Fake" if r.label == 1 else "Real",
                    "Prediction": "Fake" if r.predicted_label == 1 else "Real",
                    "✓":          "✅" if r.correct else "❌",
                    "Score":      f"{r.final_score*100:.1f}%",
                    "Time (ms)":  f"{r.total_time_ms:.0f}",
                    "Error":      r.error or "",
                }
                for mod in MODULE_NAMES:
                    sc = r.module_scores.get(mod)
                    row[MODULE_DISPLAY_NAMES.get(mod, mod)] = (
                        f"{sc*100:.0f}%" if sc is not None else "—"
                    )
                table_rows.append(row)
            st.dataframe(table_rows, use_container_width=True, hide_index=True)

        # ── Module score breakdown table ─────────────────────────────────
        st.markdown("### 📊 Module Score Summary")
        with st.expander("View module average scores (real vs fake)", expanded=False):
            mod_rows = []
            for mod in MODULE_NAMES:
                rs = result.module_real_scores.get(mod, [])
                fs = result.module_fake_scores.get(mod, [])
                mod_rows.append({
                    "Module":          MODULE_DISPLAY_NAMES.get(mod, mod),
                    "Accuracy":        f"{result.module_accuracy.get(mod, 0)*100:.1f}%",
                    "Avg Score (Real)": f"{np.mean(rs)*100:.1f}%" if rs else "—",
                    "Avg Score (Fake)": f"{np.mean(fs)*100:.1f}%" if fs else "—",
                    "Separation":      f"{(np.mean(fs)-np.mean(rs))*100:.1f}pp" if rs and fs else "—",
                })
            st.dataframe(mod_rows, use_container_width=True, hide_index=True)


def _run_single_analysis(suspicious_threshold: float, fake_threshold: float):

    st.markdown(
        """
        <div style="margin-bottom: 1rem; color: #8e9aaf;">
            Upload an image to run the deepfake forensic analysis.
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "webp"],
        key="single_upload",
        label_visibility="collapsed",
    )

    if uploaded_file is None:
        return

    image = Image.open(uploaded_file).convert("RGB")
    preview_col1, preview_col2, preview_col3 = st.columns([1, 2, 1])
    with preview_col2:
        st.image(image, use_container_width=True)

    action_col1, action_col2, action_col3 = st.columns([1, 2, 1])
    with action_col2:
        analyze_clicked = st.button("Run Forensic Analysis", type="primary", use_container_width=True, key="btn_single")

    if not analyze_clicked:
        return

    temp_image_path = _save_upload_to_temp(uploaded_file)
    try:
        progress_bar = st.progress(0)
        status_text = st.empty()

        status_text.markdown("Running normalization and metadata analysis...")
        progress_bar.progress(5)

        def update_progress(module_name: str, completed: int, total: int):
            # Reserve 5% for start, and 10% for fusion/explaining. Total 85% for modules.
            pct = 5 + int((completed / total) * 85)
            progress_bar.progress(pct)
            status_text.markdown(f"Running forensic modules... completed **{module_name.replace('_', ' ').title()}** ({completed}/{total})")

        pipeline_output = get_pipeline().analyze(temp_image_path, progress_callback=update_progress)

        status_text.markdown("Running fusion, calibration, and explainability...")
        progress_bar.progress(95)

        results = pipeline_output["results"]
        fusion_result = pipeline_output["fusion_result"]
        pipeline_stages = pipeline_output["pipeline_stages"]
        provenance = pipeline_output.get("provenance", {})

        reporter = ForensicReportGenerator()
        report_md = reporter.generate(
            uploaded_file.name,
            results,
            fusion_result,
            suspicious_threshold=suspicious_threshold,
            fake_threshold=fake_threshold,
            image=image,
            provenance=provenance,
        )
        report_pdf = reporter.generate_pdf(
            uploaded_file.name,
            results,
            fusion_result,
            suspicious_threshold=suspicious_threshold,
            fake_threshold=fake_threshold,
            image=image,
            provenance=provenance,
        )

        progress_bar.progress(100)
        status_text.markdown("Analysis complete.")

        _display_single_results(
            results,
            fusion_result,
            report_md,
            report_pdf,
            uploaded_file.name,
            suspicious_threshold,
            fake_threshold,
            pipeline_stages,
            provenance,
        )
    finally:
        if os.path.exists(temp_image_path):
            os.remove(temp_image_path)


def main():
    st.markdown(
        """
        <div style="text-align: center; padding: 2rem 0 1rem;">
            <h1>DeepLens : A hybrid AI &amp Deepfake Detector</h1>
            <p>Comprehensive forensic analysis with normalization, metadata, parallel features, fusion, calibration, and explainability.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown(
            "<div style='font-size:0.8rem;text-transform:uppercase;"
            "letter-spacing:1px;color:#8e9aaf;margin-bottom:0.4rem;'>"
            "Mode</div>",
            unsafe_allow_html=True,
        )
        page = st.radio(
            "page_selector",
            ["🔍 Single Analysis", "📊 Performance Metrics"],
            label_visibility="collapsed",
        )

        if page == "🔍 Single Analysis":
            with st.expander("Analysis Information", expanded=False):
                modules = [
                    ("Normalization", "Orientation correction, RGB normalization"),
                    ("Metadata Analysis", "EXIF/software tag review"),
                    ("Frequency", "FFT/DCT forensic branch"),
                    ("Noise", "PRNU and residual distribution"),
                    ("Compression", "ELA plus Benford cues"),
                    ("Deep Model", "ViT-based semantic branch"),
                    ("Face Consistency", "Face structural consistency"),
                    ("Patch Analysis", "Local patch anomaly scanning"),
                    ("CFA Analysis", "Color Filter Array interpolation artifacts"),
                    ("Fusion Analysis", "Weighted score aggregation"),
                ]
                for name, desc in modules:
                    st.markdown(
                        f"""
                        <div class="module-card">
                            <strong>{name}</strong><br>
                            <span style="font-size: 0.85rem; color: #8e9aaf;">{desc}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            with st.expander("Threshold Settings", expanded=False):
                suspicious_threshold = st.slider(
                    "Suspicious Threshold",
                    min_value=0.10,
                    max_value=0.60,
                    value=0.30,
                    step=0.05,
                )
                fake_threshold = st.slider(
                    "Fake / AI Threshold",
                    min_value=max(0.35, suspicious_threshold + 0.05),
                    max_value=0.95,
                    value=max(0.70, suspicious_threshold + 0.05),
                    step=0.05,
                )
        else:
            suspicious_threshold = 0.30
            fake_threshold = 0.70

    if page == "🔍 Single Analysis":
        _run_single_analysis(suspicious_threshold, fake_threshold)
    else:
        _run_metrics_page()


if __name__ == "__main__":
    main()

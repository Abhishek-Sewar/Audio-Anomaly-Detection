import streamlit as st
import numpy as np
import torch
import librosa
import librosa.display
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import time
import json
import os
from anthropic import Anthropic

from models.autoencoder import SpectrogramAutoencoder
from utils.audio import load_audio, compute_mel_spectrogram, normalize_spectrogram
from utils.anomaly import compute_anomaly_score, get_frequency_band_errors

st.set_page_config(
    page_title="Audio Anomaly Detection",
    page_icon="🔊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .metric-card {
        background: #1e1e2e;
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #313244;
    }
    .score-normal { color: #a6e3a1; }
    .score-warning { color: #f9e2af; }
    .score-anomaly { color: #f38ba8; }
    .report-box {
        background: #181825;
        border-left: 3px solid #89b4fa;
        padding: 16px 20px;
        border-radius: 0 8px 8px 0;
        font-size: 0.95rem;
        line-height: 1.7;
    }
    .stProgress > div > div { border-radius: 4px; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model(model_path: str = "models/autoencoder_weights.pt"):
    model = SpectrogramAutoencoder()
    if Path(model_path).exists():
        model.load_state_dict(torch.load(model_path, map_location="cpu"))
        st.sidebar.success("✓ Trained model loaded")
    else:
        st.sidebar.warning("⚠ No trained weights found — using untrained model. Run `python train.py` first.")
    model.eval()
    return model


def generate_report(client: Anthropic, machine_type: str, anomaly_score: float,
                    threshold: float, band_errors: dict, filename: str) -> str:
    is_anomalous = anomaly_score > threshold
    status = "ANOMALOUS" if is_anomalous else "NORMAL"

    top_bands = sorted(band_errors.items(), key=lambda x: x[1], reverse=True)[:3]
    band_summary = ", ".join([f"{b} ({v:.3f})" for b, v in top_bands])

    prompt = f"""You are an industrial audio diagnostics AI. Analyze the following machine sound inspection result and write a concise professional report.

Machine type: {machine_type}
File: {filename}
Anomaly score: {anomaly_score:.4f} (threshold: {threshold:.4f})
Status: {status}
Highest reconstruction error by frequency band: {band_summary}

Write a 3-4 sentence diagnostic report that:
1. States the verdict (normal or anomalous) clearly
2. Interprets which frequency bands showed highest deviation and what that could indicate mechanically
3. Recommends a next action

Be specific and technical. Do not use bullet points."""

    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}]
    )
    return message.content[0].text


def plot_spectrogram(mel_db: np.ndarray, sr: int, hop_length: int, title: str = "Mel Spectrogram"):
    fig = go.Figure(data=go.Heatmap(
        z=mel_db,
        colorscale="Viridis",
        showscale=True,
        colorbar=dict(title="dB", thickness=12)
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        xaxis_title="Time frame",
        yaxis_title="Mel band",
        height=240,
        margin=dict(l=0, r=0, t=36, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cdd6f4")
    )
    return fig


def plot_error_map(original: np.ndarray, reconstructed: np.ndarray):
    error = np.abs(original - reconstructed)
    fig = go.Figure(data=go.Heatmap(
        z=error,
        colorscale="Reds",
        showscale=True,
        colorbar=dict(title="Error", thickness=12)
    ))
    fig.update_layout(
        title=dict(text="Reconstruction Error Map", font=dict(size=14)),
        xaxis_title="Time frame",
        yaxis_title="Mel band",
        height=240,
        margin=dict(l=0, r=0, t=36, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cdd6f4")
    )
    return fig


def plot_band_errors(band_errors: dict):
    bands = list(band_errors.keys())
    values = list(band_errors.values())
    colors = ["#f38ba8" if v > np.mean(values) + np.std(values) else "#89b4fa" for v in values]
    fig = go.Figure(go.Bar(
        x=bands, y=values,
        marker_color=colors,
        text=[f"{v:.3f}" for v in values],
        textposition="outside"
    ))
    fig.update_layout(
        title=dict(text="Error by Frequency Band", font=dict(size=14)),
        height=220,
        margin=dict(l=0, r=0, t=36, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cdd6f4"),
        yaxis=dict(gridcolor="#313244"),
        xaxis=dict(gridcolor="#313244")
    )
    return fig


# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.title("⚙️ Configuration")

machine_type = st.sidebar.selectbox(
    "Machine Type",
    ["fan", "pump", "slider", "valve", "ToyCar", "ToyConveyor"],
    help="Select machine type to contextualize the report"
)

threshold = st.sidebar.slider(
    "Anomaly Threshold",
    min_value=0.001, max_value=0.100,
    value=0.025, step=0.001, format="%.3f",
    help="Reconstruction error above this value is flagged as anomalous"
)

api_key = st.sidebar.text_input(
    "Anthropic API Key",
    type="password",
    help="Required for AI diagnostic reports"
)

st.sidebar.markdown("---")
st.sidebar.markdown("**About**")
st.sidebar.markdown(
    "Unsupervised anomaly detection using a convolutional autoencoder on mel spectrograms. "
    "Trained only on normal samples — no anomaly labels needed."
)

# ── Main ─────────────────────────────────────────────────────────────────────
st.title("🔊 Audio Anomaly Detection")
st.markdown("Upload a machine sound recording to detect anomalies and generate a diagnostic report.")

model = load_model()

uploaded_file = st.file_uploader(
    "Upload audio file (.wav)",
    type=["wav", "mp3", "flac"],
    help="Upload a machine sound recording — normal or anomalous"
)

# Demo mode: generate synthetic audio if nothing uploaded
use_demo = st.checkbox("Use synthetic demo signal (no upload needed)", value=not bool(uploaded_file))

if use_demo and not uploaded_file:
    st.info("Demo mode: generating a synthetic test signal. Upload a real .wav file for actual analysis.")

if uploaded_file or use_demo:
    st.markdown("---")

    with st.spinner("Processing audio..."):
        if uploaded_file:
            import tempfile, soundfile as sf
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name
            audio, sr = load_audio(tmp_path)
            filename = uploaded_file.name
        else:
            # Synthetic signal: mix of tones + optional noise burst
            sr = 22050
            t = np.linspace(0, 2, sr * 2)
            audio = (0.4 * np.sin(2 * np.pi * 440 * t) +
                     0.2 * np.sin(2 * np.pi * 880 * t) +
                     0.05 * np.random.randn(len(t))).astype(np.float32)
            filename = "synthetic_demo.wav"

        mel = compute_mel_spectrogram(audio, sr)
        mel_norm = normalize_spectrogram(mel)

        # Run through autoencoder
        inp = torch.tensor(mel_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            recon = model(inp)
        recon_np = recon.squeeze().numpy()
        orig_np = mel_norm

        anomaly_score = compute_anomaly_score(orig_np, recon_np)
        band_errors = get_frequency_band_errors(orig_np, recon_np)
        is_anomalous = anomaly_score > threshold

    # ── Score header ──────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns([1, 1, 1])

    score_class = "score-anomaly" if is_anomalous else ("score-warning" if anomaly_score > threshold * 0.7 else "score-normal")
    verdict = "🔴 ANOMALY DETECTED" if is_anomalous else "🟢 NORMAL"

    with col1:
        st.metric("Anomaly Score", f"{anomaly_score:.4f}", delta=f"{anomaly_score - threshold:+.4f} vs threshold")
    with col2:
        st.metric("Verdict", verdict)
    with col3:
        st.metric("File", filename)

    # Gauge chart
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=anomaly_score,
        number=dict(valueformat=".4f", font=dict(color="#cdd6f4")),
        gauge=dict(
            axis=dict(range=[0, max(threshold * 3, anomaly_score * 1.5)],
                      tickcolor="#cdd6f4", tickfont=dict(color="#cdd6f4")),
            bar=dict(color="#f38ba8" if is_anomalous else "#a6e3a1"),
            bgcolor="#1e1e2e",
            bordercolor="#313244",
            steps=[
                dict(range=[0, threshold * 0.7], color="#1e1e2e"),
                dict(range=[threshold * 0.7, threshold], color="#2a2a3e"),
                dict(range=[threshold, threshold * 3], color="#2a1e2e"),
            ],
            threshold=dict(line=dict(color="#f9e2af", width=2), thickness=0.8, value=threshold)
        ),
        title=dict(text="Reconstruction Error", font=dict(color="#cdd6f4"))
    ))
    fig_gauge.update_layout(
        height=220, margin=dict(l=20, r=20, t=40, b=0),
        paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#cdd6f4")
    )
    st.plotly_chart(fig_gauge, use_container_width=True)

    # ── Spectrograms ──────────────────────────────────────────────────────────
    st.markdown("### Spectrogram Analysis")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.plotly_chart(plot_spectrogram(orig_np, sr, 512, "Input Spectrogram"),
                        use_container_width=True)
    with c2:
        st.plotly_chart(plot_spectrogram(recon_np, sr, 512, "Reconstructed"),
                        use_container_width=True)
    with c3:
        st.plotly_chart(plot_error_map(orig_np, recon_np), use_container_width=True)

    # ── Frequency band breakdown ──────────────────────────────────────────────
    st.markdown("### Frequency Band Errors")
    st.plotly_chart(plot_band_errors(band_errors), use_container_width=True)

    # ── LLM Report ───────────────────────────────────────────────────────────
    st.markdown("### AI Diagnostic Report")
    if api_key:
        client = Anthropic(api_key=api_key)
        with st.spinner("Generating diagnostic report..."):
            report = generate_report(client, machine_type, anomaly_score,
                                     threshold, band_errors, filename)
        st.markdown(f'<div class="report-box">{report}</div>', unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="report-box" style="border-left-color:#f9e2af; color:#6c7086;">'
            'Enter your Anthropic API key in the sidebar to generate an AI diagnostic report.'
            '</div>',
            unsafe_allow_html=True
        )

    # ── Raw data expander ─────────────────────────────────────────────────────
    with st.expander("Raw analysis data"):
        st.json({
            "filename": filename,
            "machine_type": machine_type,
            "anomaly_score": round(float(anomaly_score), 6),
            "threshold": threshold,
            "is_anomalous": bool(is_anomalous),
            "band_errors": {k: round(float(v), 6) for k, v in band_errors.items()},
            "spectrogram_shape": list(orig_np.shape),
            "sample_rate": sr
        })

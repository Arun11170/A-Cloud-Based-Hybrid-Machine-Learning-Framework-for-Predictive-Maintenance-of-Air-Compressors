"""Streamlit Production Dashboard for AirCompressorAI.

Visualizes real-time machine health, telemetry sensor trends, multi-model AI anomaly scores,
and system status. Connects exclusively via HTTP REST API (FastAPI) and contains ZERO
local model loading, local inference, or database access logic.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Optional

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------

API_BASE_URL: str = "http://localhost:8000"
DEFAULT_REFRESH_INTERVAL: int = 5

STATUS_COLORS: dict[str, str] = {
    "HEALTHY": "#28a745",  # Green
    "WARNING": "#ffc107",  # Yellow
    "CRITICAL": "#dc3545", # Red
}


# ---------------------------------------------------------------------------
# API Client Helper Functions
# ---------------------------------------------------------------------------

def fetch_api_health() -> Optional[dict[str, Any]]:
    """Calls GET /health endpoint."""
    try:
        res = requests.get(f"{API_BASE_URL}/health", timeout=3.0)
        return res.json() if res.status_code == 200 else None
    except requests.RequestException:
        return None


def fetch_latest_status() -> Optional[dict[str, Any]]:
    """Calls GET /latest-status endpoint."""
    try:
        res = requests.get(f"{API_BASE_URL}/latest-status", timeout=3.0)
        return res.json() if res.status_code == 200 else None
    except requests.RequestException:
        return None


def fetch_model_info() -> Optional[dict[str, Any]]:
    """Calls GET /admin/model-info endpoint."""
    try:
        res = requests.get(f"{API_BASE_URL}/admin/model-info", timeout=3.0)
        return res.json() if res.status_code == 200 else None
    except requests.RequestException:
        return None


def send_telemetry_predict(samples: list[dict[str, Any]]) -> Optional[list[dict[str, Any]]]:
    """Calls POST /predict endpoint with telemetry payload."""
    try:
        payload = {"samples": samples}
        res = requests.post(f"{API_BASE_URL}/predict", json=payload, timeout=5.0)
        return res.json() if res.status_code == 200 else None
    except requests.RequestException:
        return None


def generate_simulated_telemetry(n_samples: int = 60) -> list[dict[str, Any]]:
    """Generates synthetic telemetry samples for real-time visualization demo."""
    now = time.time()
    samples = []
    for i in range(n_samples):
        ts = datetime.fromtimestamp(now - (n_samples - i), tz=timezone.utc).isoformat()
        samples.append({
            "temperature": round(42.5 + (i * 0.05) + (math_sin(i) * 0.3), 2),
            "acc_x": round(0.12 + (math_sin(i * 0.5) * 0.05), 3),
            "acc_y": round(-0.08 + (math_cos(i * 0.5) * 0.04), 3),
            "acc_z": round(9.81 + (math_sin(i * 0.2) * 0.1), 3),
            "timestamp": ts,
        })
    return samples


def math_sin(x: float) -> float:
    import math
    return math.sin(x)


def math_cos(x: float) -> float:
    import math
    return math.cos(x)


# ---------------------------------------------------------------------------
# Streamlit App Layout & Rendering
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="AirCompressorAI — Health Dashboard",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # ------------------------------------------------------------------
    # Top Header
    # ------------------------------------------------------------------
    st.title("⚡ AirCompressorAI — Real-Time Industrial Health Monitor")
    st.caption("Multi-Paradigm Hybrid Anomaly Detection (EILOF + Dual-Channel KAN-AD)")

    # Sidebar Controls
    st.sidebar.header("Dashboard Settings")
    api_url_input = st.sidebar.text_input("API Base URL", value=API_BASE_URL)
    refresh_sec = st.sidebar.slider("Auto Refresh (seconds)", min_value=2, max_value=30, value=DEFAULT_REFRESH_INTERVAL)
    manual_refresh = st.sidebar.button("🔄 Manual Refresh")

    # API Connection Check
    health_data = fetch_api_health()
    if not health_data:
        st.error(
            f"❌ Unable to connect to REST API at `{api_url_input}`. "
            "Ensure the FastAPI service is running (`uvicorn api.routes:router`)."
        )
        st.stop()

    latest_status = fetch_latest_status()
    model_info = fetch_model_info()

    state_str = latest_status.get("machine_state", "HEALTHY") if latest_status else "HEALTHY"
    state_color = STATUS_COLORS.get(state_str, "#28a745")

    # ------------------------------------------------------------------
    # Row 1: KPI Gauge Cards
    # ------------------------------------------------------------------
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(
            f"""
            <div style="background-color: {state_color}; padding: 15px; border-radius: 10px; text-align: center; color: white;">
                <h3 style="margin:0;">MACHINE STATUS</h3>
                <h1 style="margin:0; font-size: 32px;">{state_str}</h1>
            </div>
            """,
            unsafe_allow_dict=True,
        )

    with col2:
        hybrid_score = latest_status.get("hybrid_score", 0.0) if latest_status else 0.0
        st.metric("Hybrid Anomaly Score", f"{hybrid_score:.4f}", delta=None)

    with col3:
        st.metric("API Service Status", "ONLINE", delta="Uptime: " + str(int(health_data.get("uptime_seconds", 0))) + "s")

    with col4:
        st.metric("Model Pipeline Version", model_info.get("model_version", "1.0.0") if model_info else "1.0.0")

    st.markdown("---")

    # ------------------------------------------------------------------
    # Run Telemetry Prediction Request
    # ------------------------------------------------------------------
    sim_samples = generate_simulated_telemetry(n_samples=60)
    predictions = send_telemetry_predict(sim_samples)

    if not predictions:
        st.warning("⚠️ Prediction payload returned empty response.")
        st.stop()

    pred_df = pd.DataFrame(predictions)
    pred_df["timestamp"] = pd.to_datetime(pred_df["timestamp"])

    latest_pred = predictions[-1]

    # ------------------------------------------------------------------
    # Row 2 & 3: Sensor Health Cards
    # ------------------------------------------------------------------
    st.subheader("📊 Primary Sensor Telemetry")
    scol1, scol2 = st.columns(2)

    with scol1:
        st.markdown("#### 🌡️ Thermal Sensor (DS18B20)")
        curr_temp = sim_samples[-1]["temperature"]
        st.metric("Current Temperature", f"{curr_temp:.2f} °C", delta=f"{curr_temp - sim_samples[0]['temperature']:.2f} °C")

    with scol2:
        st.markdown("#### 📳 Accelerometer Sensor (ADXL345)")
        ax, ay, az = sim_samples[-1]["acc_x"], sim_samples[-1]["acc_y"], sim_samples[-1]["acc_z"]
        acc_mag = (ax**2 + ay**2 + az**2) ** 0.5
        st.metric("Acceleration Magnitude", f"{acc_mag:.3f} m/s²", delta=f"X:{ax:.2f} Y:{ay:.2f} Z:{az:.2f}")

    # ------------------------------------------------------------------
    # Row 4: Plotly Historical Trend Charts
    # ------------------------------------------------------------------
    st.subheader("📈 Real-Time Trend Analysis")
    tcol1, tcol2 = st.columns(2)

    with tcol1:
        fig_hybrid = go.Figure()
        fig_hybrid.add_trace(
            go.Scatter(
                x=pred_df["timestamp"],
                y=pred_df["hybrid_score"],
                mode="lines+markers",
                name="Hybrid Score",
                line=dict(color="#636EFA", width=3),
            )
        )
        fig_hybrid.update_layout(
            title="Composite Hybrid Anomaly Score History",
            xaxis_title="Time (UTC)",
            yaxis_title="Score",
            template="plotly_dark",
            height=300,
        )
        st.plotly_chart(fig_hybrid, use_container_width=True)

    with tcol2:
        fig_decomp = go.Figure()
        fig_decomp.add_trace(
            go.Scatter(
                x=pred_df["timestamp"],
                y=pred_df["vibration_score"],
                name="KAN-AD Vibration",
                line=dict(color="#EF553B"),
            )
        )
        fig_decomp.add_trace(
            go.Scatter(
                x=pred_df["timestamp"],
                y=pred_df["temperature_score"],
                name="KAN-AD Thermal",
                line=dict(color="#00CC96"),
            )
        )
        fig_decomp.add_trace(
            go.Scatter(
                x=pred_df["timestamp"],
                y=pred_df["eilof_score"],
                name="EILOF Density",
                line=dict(color="#AB63FA", dash="dash"),
            )
        )
        fig_decomp.update_layout(
            title="Multi-Paradigm Score Decomposition",
            xaxis_title="Time (UTC)",
            yaxis_title="Raw Model Score",
            template="plotly_dark",
            height=300,
        )
        st.plotly_chart(fig_decomp, use_container_width=True)

    # ------------------------------------------------------------------
    # Row 5: AI Model Decomposition Table
    # ------------------------------------------------------------------
    st.subheader("🧠 Multi-Model Anomaly Breakdown")
    col_e, col_kv, col_kt, col_h = st.columns(4)

    with col_e:
        st.metric("EILOF Score (Density)", f"{latest_pred['eilof_score']:.4f}")
    with col_kv:
        st.metric("KAN-AD Vibration Error", f"{latest_pred['vibration_score']:.4f}")
    with col_kt:
        st.metric("KAN-AD Thermal Error", f"{latest_pred['temperature_score']:.4f}")
    with col_h:
        st.metric("Final Hybrid Score", f"{latest_pred['hybrid_score']:.4f}")

    # ------------------------------------------------------------------
    # Row 6: System Metadata
    # ------------------------------------------------------------------
    st.subheader("⚙️ Deployed System Metadata")
    if model_info:
        st.json(model_info)

    # Auto Refresh Logic
    time.sleep(refresh_sec)
    st.rerun()


if __name__ == "__main__":
    main()

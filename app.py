import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ab_stats import calculate_sample_size, load_tiktok_data, run_ab_test

st.set_page_config(
    page_title="A/B Test & Experimentation Analyzer",
    page_icon="🧪",
    layout="wide",
)

st.title("🧪 A/B Test & Experimentation Analyzer")
st.caption("Pure Python (Pandas + SciPy + Plotly + Streamlit) · Real TikTok Engagement Dataset + Custom CSV Support")

# --- Data Source Selection ---
st.sidebar.header("📂 Data Source")
uploaded_file = st.sidebar.file_uploader("Upload your own CSV (optional)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.sidebar.success(f"Loaded custom CSV ({len(df)} rows)")
else:
    df = load_tiktok_data()
    st.sidebar.info(f"Using built-in TikTok dataset ({len(df)} videos)")

# --- Experiment Configuration ---
st.sidebar.header("🎛️ Experiment Controls")
categorical_cols = [c for c in df.columns if df[c].nunique() == 2]
numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in ["fans"]]

if not categorical_cols or not numeric_cols:
    st.error("Dataset needs at least one 2-group column (Control/Treatment) and one numeric metric column.")
    st.stop()

group_col = st.sidebar.selectbox("Split Group Column (2 groups)", options=categorical_cols)
groups = df[group_col].dropna().unique().tolist()
control_label = st.sidebar.selectbox("Control Group (A)", options=groups, index=0)
treatment_label = [g for g in groups if g != control_label][0]

default_metric_idx = numeric_cols.index("engagement_rate") if "engagement_rate" in numeric_cols else 0
metric_col = st.sidebar.selectbox("Target Metric", options=numeric_cols, index=default_metric_idx)

alpha = st.sidebar.slider("Significance Level (α)", min_value=0.01, max_value=0.10, value=0.05, step=0.01)

# --- Run Statistical Test ---
control_series = df[df[group_col] == control_label][metric_col]
treatment_series = df[df[group_col] == treatment_label][metric_col]
res = run_ab_test(control_series, treatment_series, alpha=alpha)

# --- Top KPIs ---
c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Control ({control_label})", f"{res['control_mean']:.2f}", f"n = {res['n_control']}")
c2.metric(f"Treatment ({treatment_label})", f"{res['treatment_mean']:.2f}", f"n = {res['n_treatment']}")
c3.metric("Relative Lift", f"{res['rel_lift_pct']:+.2f}%")
c4.metric("Welch's t-test p-value", f"{res['p_value_ttest']:.4f}", "Significant ✅" if res["significant"] else "Not Significant ❌")

st.divider()

tab1, tab2, tab3 = st.tabs(["📊 Distribution & Hypothesis Test", "🎯 Confidence Interval", "📐 Sample Size Planner"])

with tab1:
    st.subheader(f"Distribution of `{metric_col}`: {control_label} vs. {treatment_label}")
    fig_dist = px.box(
        df,
        x=group_col,
        y=metric_col,
        color=group_col,
        points="all",
        title=f"{metric_col} Comparison (Mann-Whitney U p-value: {res['p_value_mannwhitney']:.4f})",
    )
    st.plotly_chart(fig_dist, use_container_width=True)

with tab2:
    st.subheader(f"{int((1 - alpha) * 100)}% Confidence Interval for Mean Difference")
    fig_ci = go.Figure()
    fig_ci.add_trace(
        go.Scatter(
            x=[res["diff"]],
            y=["Difference (Treatment - Control)"],
            error_x=dict(
                type="data",
                symmetric=False,
                array=[res["ci_high"] - res["diff"]],
                arrayminus=[res["diff"] - res["ci_low"]],
                thickness=3,
                width=10,
            ),
            mode="markers",
            marker=dict(size=14, color="#2563eb"),
        )
    )
    fig_ci.add_vline(x=0, line_dash="dash", line_color="red", annotation_text="No Effect (0)")
    fig_ci.update_layout(height=300, xaxis_title=f"Difference in {metric_col}")
    st.plotly_chart(fig_ci, use_container_width=True)

    st.write(
        f"**Interpretation:** We are **{int((1 - alpha) * 100)}% confident** that the true difference "
        f"lies between **{res['ci_low']:.3f}** and **{res['ci_high']:.3f}**."
    )

with tab3:
    st.subheader("Interactive Sample Size Calculator")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        baseline = st.slider("Baseline Conversion Rate (%)", min_value=1.0, max_value=50.0, value=10.0, step=1.0)
    with col_b:
        mde = st.slider("Minimum Detectable Effect (%)", min_value=5, max_value=50, value=15, step=5)
    with col_c:
        power = st.slider("Statistical Power (1 - β)", min_value=0.70, max_value=0.95, value=0.80, step=0.05)

    req_n = calculate_sample_size(baseline / 100.0, mde, alpha=alpha, power=power)
    st.metric("Required Sample Size Per Group", f"{req_n:,} users")

    mde_range = list(range(5, 55, 5))
    curve_df = pd.DataFrame(
        {
            "MDE (%)": mde_range,
            "Sample Size Per Group": [
                calculate_sample_size(baseline / 100.0, m, alpha=alpha, power=power) for m in mde_range
            ],
        }
    )
    fig_curve = px.line(
        curve_df,
        x="MDE (%)",
        y="Sample Size Per Group",
        markers=True,
        title="Sample Size Required vs. Minimum Detectable Effect",
    )
    st.plotly_chart(fig_curve, use_container_width=True)

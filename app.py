import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


THEMES = {
    "Royal Blue": {
        "accent": "#2563EB",
        "bg1": "#f6f8fc",
        "bg2": "#e8eefb",
        "card_bg": "#ffffff",
        "text_main": "#0f172a",
        "text_soft": "#64748b",
    },
    "Sunset Neon": {
        "accent": "#FF4D6D",
        "bg1": "#fff6f8",
        "bg2": "#ffe4ec",
        "card_bg": "#ffffff",
        "text_main": "#2d0a15",
        "text_soft": "#7f2f3f",
    },
    "Emerald Tech": {
        "accent": "#10B981",
        "bg1": "#f3fbf8",
        "bg2": "#e2f7ef",
        "card_bg": "#ffffff",
        "text_main": "#052e2b",
        "text_soft": "#2f5e59",
    },
    "Midnight Pro": {
        "accent": "#7C3AED",
        "bg1": "#0f172a",
        "bg2": "#1e293b",
        "card_bg": "#111827",
        "text_main": "#e2e8f0",
        "text_soft": "#94a3b8",
    },
}


def inject_styles(theme: dict) -> None:
    accent_hex = theme["accent"]
    st.markdown(
        f"""
        <style>
            .stApp {{
                background: linear-gradient(160deg, {theme["bg1"]} 0%, {theme["bg2"]} 100%);
            }}
            .block-container {{
                padding-top: 1.4rem;
                padding-bottom: 1rem;
            }}
            .dashboard-card {{
                background: {theme["card_bg"]};
                border: 1px solid color-mix(in srgb, {accent_hex} 20%, #cbd5e1);
                border-left: 4px solid {accent_hex};
                border-radius: 14px;
                padding: 14px 16px;
                box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
                margin-bottom: 0.6rem;
            }}
            .glass-panel {{
                background: color-mix(in srgb, {theme["card_bg"]} 80%, transparent);
                border: 1px solid color-mix(in srgb, {accent_hex} 25%, #94a3b8);
                backdrop-filter: blur(4px);
                border-radius: 14px;
                padding: 12px 14px;
                margin-bottom: 0.6rem;
            }}
            .card-title {{
                font-size: 0.85rem;
                color: {theme["text_soft"]};
                margin-bottom: 4px;
            }}
            .card-value {{
                font-size: 1.35rem;
                font-weight: 700;
                color: {theme["text_main"]};
            }}
            .section-title {{
                font-size: 1.05rem;
                font-weight: 700;
                margin: 0.25rem 0 0.75rem;
                color: {theme["text_main"]};
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def preprocess_input(raw_input_df: pd.DataFrame, training_columns: pd.Index) -> pd.DataFrame:
    encoded = pd.get_dummies(raw_input_df)
    for col in training_columns:
        if col not in encoded.columns:
            encoded[col] = 0
    encoded = encoded[training_columns]
    return encoded


def draw_feature_charts(encoded_df: pd.DataFrame, chart_style: str, top_n: int, accent_hex: str) -> None:
    non_zero = encoded_df.iloc[0].sort_values(ascending=False)
    non_zero = non_zero[non_zero > 0]
    if non_zero.empty:
        st.info("No non-zero feature values available for charting yet.")
        return
    top_features = non_zero.head(top_n)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-title">Feature Profile</div>', unsafe_allow_html=True)
        fig1, ax1 = plt.subplots(figsize=(8, 3.6))
        if chart_style == "Horizontal Bar":
            ax1.barh(top_features.index, top_features.values, color=accent_hex, alpha=0.85)
            ax1.invert_yaxis()
        else:
            ax1.bar(top_features.index, top_features.values, color=accent_hex, alpha=0.85)
            ax1.tick_params(axis="x", labelrotation=45)
        ax1.grid(axis="y", alpha=0.2)
        fig1.tight_layout()
        st.pyplot(fig1)

    with col2:
        st.markdown('<div class="section-title">Feature Share</div>', unsafe_allow_html=True)
        fig2, ax2 = plt.subplots(figsize=(6, 3.6))
        ax2.pie(
            top_features.values,
            labels=top_features.index,
            autopct="%1.1f%%",
            startangle=70,
            wedgeprops={"edgecolor": "white", "linewidth": 1},
        )
        ax2.axis("equal")
        fig2.tight_layout()
        st.pyplot(fig2)


def draw_radar_chart(encoded_df: pd.DataFrame, top_n: int, accent_hex: str) -> None:
    values = encoded_df.iloc[0].sort_values(ascending=False)
    values = values[values > 0].head(top_n)
    if values.empty:
        st.info("Radar view will appear after non-zero inputs are provided.")
        return

    labels = values.index.tolist()
    data = values.values.tolist()
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    data += data[:1]
    angles += angles[:1]

    fig = plt.figure(figsize=(6, 4))
    ax = fig.add_subplot(111, polar=True)
    ax.plot(angles, data, color=accent_hex, linewidth=2)
    ax.fill(angles, data, color=accent_hex, alpha=0.2)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=8)
    ax.grid(alpha=0.25)
    st.pyplot(fig)


def chatbot_response(user_text: str, bot_mode: str) -> str:
    txt = user_text.lower().strip()
    prediction = st.session_state.get("last_prediction")
    latest_input = st.session_state.get("latest_input")
    style = {
        "Executive": "Executive summary: ",
        "Technical": "Technical view: ",
        "Mentor": "Mentor tip: ",
    }.get(bot_mode, "")

    if any(k in txt for k in ["hi", "hello", "hey"]):
        return f"{style}Hello! I can explain predictions, suggest checks, and help tune your settings."
    if "predict" in txt or "result" in txt:
        if prediction is None:
            return f"{style}No prediction yet. Click **Predict Output** first, then ask me to explain the result."
        return f"{style}Latest prediction is **{prediction:.2f} parts/hour**. Ask me for top factors or improvement actions."
    if "factor" in txt or "feature" in txt or "important" in txt:
        if latest_input is None:
            return f"{style}Run one prediction first so I can reference the latest feature profile."
        series = latest_input.iloc[0].sort_values(ascending=False)
        top = series.head(5)
        pairs = [f"{k}={v:.2f}" for k, v in top.items()]
        return f"{style}Top active input features: " + ", ".join(pairs)
    if "improve" in txt or "optimize" in txt:
        return style + (
            "To improve output, start by increasing controllable machine/process settings and reducing downtime-related features. "
            "Test one change at a time and compare predictions."
        )
    return style + (
        "I can help with: **latest prediction**, **top features**, and **optimization suggestions**. "
        "Try asking: 'What are the top factors?'"
    )


st.set_page_config(page_title="Smart Manufacturing Dashboard", page_icon="🏭", layout="wide")

# Sidebar controls (customizable dashboard)
st.sidebar.title("Dashboard Controls")
theme_name = st.sidebar.selectbox("Theme", list(THEMES.keys()), index=0)
theme = THEMES[theme_name]
accent_color = st.sidebar.color_picker("Accent Color Override", theme["accent"])
chart_style = st.sidebar.selectbox("Chart Style", ["Vertical Bar", "Horizontal Bar"])
top_n_features = st.sidebar.slider("Top Features In Charts", min_value=5, max_value=25, value=12, step=1)
radar_top_n = st.sidebar.slider("Radar Feature Count", min_value=3, max_value=12, value=6, step=1)
chatbot_mode = st.sidebar.selectbox("Chatbot Style", ["Executive", "Technical", "Mentor"], index=0)
enable_live_predict = st.sidebar.toggle("Live Prediction (auto-update)", value=False)
show_raw_encoded = st.sidebar.toggle("Show Encoded Input Data", value=False)
show_dataset_preview = st.sidebar.toggle("Show Dataset Preview", value=False)

theme["accent"] = accent_color
inject_styles(theme)

st.title("Smart Manufacturing Professional Dashboard")
st.caption("Unique app-style experience with advanced analytics, theming, simulation, and chatbot guidance.")

with open("pipeline.pkl", "rb") as f:
    model, scaler, columns = pickle.load(f)

df = pd.read_csv("manufacturing_dataset_1000_samples.csv")
if "Timestamp" in df.columns:
    df = df.drop(columns=["Timestamp"])

target_col = "Parts_Per_Hour" if "Parts_Per_Hour" in df.columns else None
feature_columns = df.drop(columns=[target_col]).columns if target_col else df.columns

tab_dash, tab_chat, tab_data = st.tabs(["Dashboard", "Chatbot", "Data"])

with tab_dash:
    left, right = st.columns([1.05, 1.95], gap="large")

    with left:
        st.markdown('<div class="section-title">Input Features</div>', unsafe_allow_html=True)
        input_data = {}
        for col in feature_columns:
            if df[col].dtype == "object":
                options = list(df[col].dropna().unique())
                input_data[col] = st.selectbox(col, options=options, index=0)
            else:
                input_data[col] = st.number_input(col, value=float(df[col].mean()))

        raw_input_df = pd.DataFrame([input_data])
        encoded_input = preprocess_input(raw_input_df, columns)
        input_scaled = scaler.transform(encoded_input)
        live_prediction = float(model.predict(input_scaled)[0])

        predict_triggered = st.button("Predict Output", width="stretch", type="primary")
        if predict_triggered or enable_live_predict:
            try:
                st.session_state["last_prediction"] = live_prediction
                st.session_state["latest_input"] = encoded_input.copy()
            except Exception as ex:
                st.error(f"Prediction failed: {ex}")

        with st.container():
            st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
            st.markdown("**Scenario Simulator**")
            scenario_factor = st.slider("What-if multiplier", min_value=0.50, max_value=1.50, value=1.00, step=0.01)
            simulated_scaled = input_scaled * scenario_factor
            scenario_prediction = float(model.predict(simulated_scaled)[0])
            st.write(f"Scenario Prediction: **{scenario_prediction:.2f} pph**")
            st.markdown("</div>", unsafe_allow_html=True)

    with right:
        prediction = st.session_state.get("last_prediction")
        encoded_for_view = st.session_state.get("latest_input", encoded_input)
        benchmark = float(df[target_col].mean()) if target_col else 0.0
        delta = ((prediction - benchmark) / benchmark * 100) if prediction is not None and benchmark else 0.0

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                f'<div class="dashboard-card"><div class="card-title">Predicted Output</div><div class="card-value">{(f"{prediction:.2f}" if prediction is not None else "--")} pph</div></div>',
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f'<div class="dashboard-card"><div class="card-title">Feature Count</div><div class="card-value">{len(feature_columns)}</div></div>',
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f'<div class="dashboard-card"><div class="card-title">Performance vs Avg</div><div class="card-value">{delta:+.1f}%</div></div>',
                unsafe_allow_html=True,
            )

        draw_feature_charts(encoded_for_view, chart_style, top_n_features, accent_color)
        st.markdown('<div class="section-title">Radar Intelligence View</div>', unsafe_allow_html=True)
        draw_radar_chart(encoded_for_view, radar_top_n, accent_color)

        if prediction is not None:
            if prediction >= benchmark * 1.1:
                st.success("Production outlook is strong: predicted output is significantly above dataset average.")
            elif prediction <= benchmark * 0.9:
                st.warning("Potential risk detected: predicted output is below typical average. Review key settings.")
            else:
                st.info("Predicted output is around average. Tune one or two key features to improve performance.")

        if show_raw_encoded:
            st.markdown('<div class="section-title">Encoded Input Snapshot</div>', unsafe_allow_html=True)
            st.dataframe(encoded_for_view.T.rename(columns={0: "value"}), width="stretch", height=280)

with tab_chat:
    st.markdown('<div class="section-title">Manufacturing Assistant</div>', unsafe_allow_html=True)
    st.caption("Ask for prediction explanation, top factors, or optimization suggestions.")

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = [
            {
                "role": "assistant",
                "content": "I am ready. Ask about your latest prediction, top features, or how to improve throughput.",
            }
        ]

    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    user_prompt = st.chat_input("Ask the assistant...")
    if user_prompt:
        st.session_state["chat_history"].append({"role": "user", "content": user_prompt})
        reply = chatbot_response(user_prompt, chatbot_mode)
        st.session_state["chat_history"].append({"role": "assistant", "content": reply})
        st.rerun()

with tab_data:
    st.markdown('<div class="section-title">Dataset Explorer</div>', unsafe_allow_html=True)
    st.metric("Rows", f"{len(df):,}")
    st.metric("Columns", f"{len(df.columns):,}")
    if show_dataset_preview:
        st.dataframe(df.head(100), width="stretch", height=380)
    else:
        st.info("Enable 'Show Dataset Preview' in the sidebar to inspect data.")

    st.markdown('<div class="section-title">Quick Export</div>', unsafe_allow_html=True)
    export_payload = {
        "theme": theme_name,
        "last_prediction": st.session_state.get("last_prediction"),
        "top_feature_count": top_n_features,
    }
    st.download_button(
        "Download Session Snapshot (CSV)",
        data=pd.DataFrame([export_payload]).to_csv(index=False),
        file_name="dashboard_session_snapshot.csv",
        mime="text/csv",
        width="stretch",
    )
from __future__ import annotations

import html
import io
import json
import pickle
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
    auc,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize


warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="RxInsight AI | Drug Classification Intelligence",
    page_icon="RX",
    layout="wide",
    initial_sidebar_state="expanded",
)


APP_DIR = Path(__file__).resolve().parent
TARGET_COLUMN = "Drug"
FEATURE_COLUMNS = ["Age", "Sex", "BP", "Cholesterol", "Na_to_K"]
RANDOM_STATE = 42

PROJECT = {
    "title": "RxInsight AI",
    "subtitle": "Drug Classification Intelligence Platform",
    "domain": "Healthcare",
    "algorithm": "Support Vector Machine benchmark with production sklearn pipeline",
    "target": TARGET_COLUMN,
    "description": (
        "A clinical analytics dashboard for classifying drug categories from "
        "patient profile markers such as age, sex, blood pressure, cholesterol, "
        "and sodium-to-potassium ratio."
    ),
}

PAGE_OPTIONS = [
    "Home",
    "Prediction",
    "Analytics Dashboard",
    "Data Insights",
    "Model Performance",
    "About Project",
]

DRUG_RECOMMENDATIONS = {
    "DrugY": [
        "Review the elevated Na_to_K signal and confirm the full clinical context.",
        "Prioritize medication history, contraindications, and renal profile checks.",
        "Schedule physician review before any prescription change.",
    ],
    "drugA": [
        "Validate age-sensitive blood pressure indicators before final selection.",
        "Compare with allergy history and concurrent treatment plan.",
        "Use as a decision-support signal, not as an automated prescription.",
    ],
    "drugB": [
        "Confirm blood pressure status and monitor patient response closely.",
        "Check for class-specific interactions in the active medication list.",
        "Escalate to a clinician when patient vitals are unstable.",
    ],
    "drugC": [
        "Review cholesterol and BP interaction patterns in the patient record.",
        "Use follow-up testing when confidence is below the clinical threshold.",
        "Document the model result alongside clinician assessment.",
    ],
    "drugX": [
        "Validate normal-to-low risk profile markers before clinical action.",
        "Compare model output with current guidelines and patient tolerance.",
        "Monitor outcome after treatment plan confirmation.",
    ],
}

DRUG_COLORS = {
    "DrugY": "#14b8a6",
    "drugA": "#2563eb",
    "drugB": "#7c3aed",
    "drugC": "#f59e0b",
    "drugX": "#ef4444",
}


def escape(value: Any) -> str:
    return html.escape(str(value))


def asset_candidates(file_name: str, folders: Iterable[str]) -> List[Path]:
    candidates = [APP_DIR / file_name]
    candidates.extend(APP_DIR / folder / file_name for folder in folders)
    if file_name == "drug200.csv":
        candidates.append(
            Path.home()
            / ".cache/kagglehub/datasets/prathamtripathi/drug-classification/versions/1/drug200.csv"
        )
    if file_name == "SVMmodel.pkl":
        candidates.append(Path("/Users/yashodip/Documents/ML MODELS/SVMmodel.pkl"))
    return candidates


def install_sklearn_pickle_compatibility() -> None:
    try:
        import sklearn.compose._column_transformer as column_transformer

        if not hasattr(column_transformer, "_RemainderColsList"):
            class _RemainderColsList(list):
                pass

            column_transformer._RemainderColsList = _RemainderColsList
    except Exception:
        return


@st.cache_data(show_spinner=False)
def load_dataset() -> Tuple[pd.DataFrame, str]:
    for candidate in asset_candidates("drug200.csv", ["data", "dataset", "assets"]):
        if candidate.exists():
            df = pd.read_csv(candidate)
            return df, str(candidate)
    raise FileNotFoundError("drug200.csv was not found beside app.py or in data/.")


@st.cache_resource(show_spinner=False)
def load_model() -> Tuple[Any, str]:
    last_error: Optional[Exception] = None
    for candidate in asset_candidates("SVMmodel.pkl", ["models", "model", "assets"]):
        if candidate.exists():
            try:
                install_sklearn_pickle_compatibility()
                with candidate.open("rb") as model_file:
                    return pickle.load(model_file), str(candidate)
            except Exception as exc:  # pragma: no cover - visible in app UI
                last_error = exc
    if last_error:
        raise RuntimeError(f"Model file was found but could not be loaded: {last_error}")
    raise FileNotFoundError("SVMmodel.pkl was not found beside app.py or in models/.")


def model_feature_names(model: Any, df: pd.DataFrame) -> List[str]:
    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        return [str(name) for name in list(names)]
    return [column for column in FEATURE_COLUMNS if column in df.columns]


def get_estimator(model: Any) -> Any:
    if hasattr(model, "named_steps") and "model" in model.named_steps:
        return model.named_steps["model"]
    if hasattr(model, "steps") and model.steps:
        return model.steps[-1][1]
    return model


def model_classes(model: Any) -> List[str]:
    estimator = get_estimator(model)
    classes = getattr(estimator, "classes_", None)
    if classes is None:
        classes = getattr(model, "classes_", None)
    if classes is None:
        return []
    return [str(label) for label in list(classes)]


def predict_probability(model: Any, features: pd.DataFrame) -> Optional[np.ndarray]:
    if hasattr(model, "predict_proba"):
        try:
            return np.asarray(model.predict_proba(features))
        except Exception:
            return None
    if hasattr(model, "decision_function"):
        try:
            scores = np.asarray(model.decision_function(features))
            if scores.ndim == 1:
                scores = np.column_stack([-scores, scores])
            scores = scores - np.max(scores, axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            return exp_scores / exp_scores.sum(axis=1, keepdims=True)
        except Exception:
            return None
    return None


def apply_theme(theme: str) -> None:
    palettes = {
        "Dark": {
            "bg": "#111318",
            "surface": "rgba(24, 27, 35, 0.86)",
            "surface_2": "rgba(33, 37, 48, 0.72)",
            "text": "#f8fafc",
            "muted": "#b6c2d1",
            "border": "rgba(255, 255, 255, 0.12)",
            "shadow": "rgba(0, 0, 0, 0.36)",
            "accent": "#14b8a6",
            "accent_2": "#f59e0b",
            "accent_3": "#ef4444",
        },
        "Light": {
            "bg": "#f6faf8",
            "surface": "rgba(255, 255, 255, 0.86)",
            "surface_2": "rgba(246, 250, 248, 0.9)",
            "text": "#13201f",
            "muted": "#52605f",
            "border": "rgba(19, 32, 31, 0.12)",
            "shadow": "rgba(16, 24, 40, 0.12)",
            "accent": "#0f9f8f",
            "accent_2": "#d97706",
            "accent_3": "#dc2626",
        },
    }
    p = palettes[theme]
    st.session_state["_plot_font_color"] = p["text"]
    st.session_state["_plot_grid_color"] = "rgba(148, 163, 184, 0.22)"
    st.markdown(
        f"""
        <style>
            :root {{
                --rx-bg: {p["bg"]};
                --rx-surface: {p["surface"]};
                --rx-surface-2: {p["surface_2"]};
                --rx-text: {p["text"]};
                --rx-muted: {p["muted"]};
                --rx-border: {p["border"]};
                --rx-shadow: {p["shadow"]};
                --rx-accent: {p["accent"]};
                --rx-accent-2: {p["accent_2"]};
                --rx-accent-3: {p["accent_3"]};
            }}

            .stApp {{
                background:
                    linear-gradient(135deg, rgba(20, 184, 166, 0.10), transparent 32%),
                    linear-gradient(225deg, rgba(245, 158, 11, 0.08), transparent 36%),
                    var(--rx-bg);
                color: var(--rx-text);
            }}

            [data-testid="stSidebar"] {{
                background: var(--rx-surface);
                border-right: 1px solid var(--rx-border);
                backdrop-filter: blur(18px);
            }}

            [data-testid="stSidebar"] * {{
                color: var(--rx-text);
            }}

            .block-container {{
                padding-top: 1.35rem;
                padding-bottom: 2.5rem;
                max-width: 1420px;
            }}

            h1, h2, h3, h4, h5, h6, p, li, label, span {{
                letter-spacing: 0;
            }}

            .rx-brand {{
                padding: 1rem 0.95rem;
                margin-bottom: 0.75rem;
                border: 1px solid var(--rx-border);
                border-radius: 8px;
                background: linear-gradient(135deg, rgba(20, 184, 166, 0.18), rgba(245, 158, 11, 0.10));
                box-shadow: 0 16px 40px var(--rx-shadow);
            }}

            .rx-brand-title {{
                font-size: 1.25rem;
                font-weight: 800;
                color: var(--rx-text);
                line-height: 1.2;
            }}

            .rx-brand-subtitle {{
                margin-top: 0.28rem;
                color: var(--rx-muted);
                font-size: 0.86rem;
            }}

            .rx-hero {{
                position: relative;
                overflow: hidden;
                padding: clamp(1.3rem, 3vw, 2.6rem);
                border: 1px solid var(--rx-border);
                border-radius: 8px;
                background:
                    linear-gradient(135deg, rgba(20, 184, 166, 0.26), rgba(37, 99, 235, 0.15) 42%, rgba(245, 158, 11, 0.15)),
                    var(--rx-surface);
                box-shadow: 0 22px 60px var(--rx-shadow);
            }}

            .rx-hero-grid {{
                display: grid;
                grid-template-columns: minmax(0, 1.25fr) minmax(260px, 0.75fr);
                gap: 1rem;
                align-items: stretch;
            }}

            .rx-eyebrow {{
                color: var(--rx-accent);
                font-size: 0.76rem;
                font-weight: 800;
                text-transform: uppercase;
                letter-spacing: 0;
                margin-bottom: 0.5rem;
            }}

            .rx-hero h1 {{
                color: var(--rx-text);
                margin: 0;
                font-size: clamp(2.1rem, 4vw, 4.2rem);
                line-height: 1.04;
                font-weight: 900;
                letter-spacing: 0;
            }}

            .rx-hero p {{
                margin: 0.9rem 0 0;
                max-width: 820px;
                color: var(--rx-muted);
                font-size: clamp(1rem, 1.5vw, 1.16rem);
                line-height: 1.65;
            }}

            .rx-hero-panel {{
                min-height: 100%;
                border: 1px solid var(--rx-border);
                border-radius: 8px;
                padding: 1rem;
                background: rgba(255, 255, 255, 0.07);
                display: grid;
                gap: 0.75rem;
            }}

            .rx-section {{
                margin: 1.45rem 0 0.85rem;
            }}

            .rx-section h2 {{
                margin: 0;
                color: var(--rx-text);
                font-size: clamp(1.35rem, 2.3vw, 2.05rem);
                line-height: 1.2;
                font-weight: 850;
            }}

            .rx-section p {{
                margin: 0.4rem 0 0;
                color: var(--rx-muted);
                line-height: 1.55;
            }}

            .rx-card, .rx-metric, .rx-panel {{
                border: 1px solid var(--rx-border);
                border-radius: 8px;
                background: var(--rx-surface);
                box-shadow: 0 16px 42px var(--rx-shadow);
                backdrop-filter: blur(16px);
            }}

            .rx-card {{
                padding: 1.05rem;
                min-height: 150px;
                transition: transform 180ms ease, border-color 180ms ease, box-shadow 180ms ease;
            }}

            .rx-card:hover {{
                transform: translateY(-3px);
                border-color: rgba(20, 184, 166, 0.45);
                box-shadow: 0 22px 56px var(--rx-shadow);
            }}

            .rx-card h3 {{
                margin: 0;
                color: var(--rx-text);
                font-size: 1.02rem;
                line-height: 1.35;
            }}

            .rx-card p {{
                margin: 0.58rem 0 0;
                color: var(--rx-muted);
                line-height: 1.55;
                font-size: 0.94rem;
            }}

            .rx-metric {{
                padding: 0.95rem;
                min-height: 122px;
                border-top: 3px solid var(--metric-color, var(--rx-accent));
            }}

            .rx-metric-label {{
                color: var(--rx-muted);
                font-size: 0.78rem;
                font-weight: 750;
                text-transform: uppercase;
            }}

            .rx-metric-value {{
                margin-top: 0.36rem;
                color: var(--rx-text);
                font-size: clamp(1.5rem, 2.3vw, 2.18rem);
                line-height: 1.12;
                font-weight: 900;
            }}

            .rx-metric-note {{
                margin-top: 0.42rem;
                color: var(--rx-muted);
                font-size: 0.84rem;
                line-height: 1.35;
            }}

            .rx-panel {{
                padding: 1.05rem;
                margin-bottom: 1rem;
            }}

            .rx-pill {{
                display: inline-flex;
                align-items: center;
                gap: 0.35rem;
                padding: 0.34rem 0.58rem;
                border: 1px solid var(--rx-border);
                border-radius: 999px;
                background: var(--rx-surface-2);
                color: var(--rx-text);
                font-size: 0.82rem;
                font-weight: 760;
                white-space: nowrap;
            }}

            .rx-status {{
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 0.85rem;
                padding: 0.74rem 0.82rem;
                border: 1px solid var(--rx-border);
                border-radius: 8px;
                background: var(--rx-surface-2);
            }}

            .rx-status strong {{
                color: var(--rx-text);
                font-size: 0.96rem;
            }}

            .rx-status span {{
                color: var(--rx-muted);
                font-size: 0.84rem;
            }}

            .rx-alert {{
                padding: 0.95rem 1rem;
                border-left: 4px solid var(--rx-accent-2);
                border-radius: 8px;
                background: var(--rx-surface);
                color: var(--rx-muted);
                line-height: 1.55;
                margin: 0.8rem 0;
            }}

            .stButton > button,
            .stDownloadButton > button {{
                border: 1px solid rgba(20, 184, 166, 0.45);
                border-radius: 8px;
                background: linear-gradient(135deg, #14b8a6, #2563eb);
                color: white;
                font-weight: 800;
                min-height: 2.8rem;
                box-shadow: 0 14px 30px rgba(20, 184, 166, 0.22);
                transition: transform 160ms ease, filter 160ms ease, box-shadow 160ms ease;
            }}

            .stButton > button:hover,
            .stDownloadButton > button:hover {{
                transform: translateY(-2px);
                filter: brightness(1.06);
                box-shadow: 0 18px 38px rgba(37, 99, 235, 0.28);
                color: white;
            }}

            div[data-testid="stMetric"] {{
                border: 1px solid var(--rx-border);
                border-radius: 8px;
                padding: 0.9rem;
                background: var(--rx-surface);
                box-shadow: 0 16px 42px var(--rx-shadow);
            }}

            div[data-testid="stDataFrame"],
            div[data-testid="stTable"] {{
                border: 1px solid var(--rx-border);
                border-radius: 8px;
                overflow: hidden;
            }}

            .stTabs [data-baseweb="tab-list"] {{
                gap: 0.45rem;
            }}

            .stTabs [data-baseweb="tab"] {{
                border: 1px solid var(--rx-border);
                border-radius: 8px;
                background: var(--rx-surface-2);
                padding: 0.55rem 0.9rem;
                color: var(--rx-text);
            }}

            @keyframes rxFadeUp {{
                from {{ opacity: 0; transform: translateY(10px); }}
                to {{ opacity: 1; transform: translateY(0); }}
            }}

            .rx-hero, .rx-card, .rx-metric, .rx-panel {{
                animation: rxFadeUp 420ms ease both;
            }}

            @media (max-width: 900px) {{
                .rx-hero-grid {{
                    grid-template-columns: 1fr;
                }}
                .block-container {{
                    padding-left: 1rem;
                    padding-right: 1rem;
                }}
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: Any, note: str = "", color: str = "#14b8a6") -> None:
    st.markdown(
        f"""
        <div class="rx-metric" style="--metric-color:{escape(color)};">
            <div class="rx-metric-label">{escape(label)}</div>
            <div class="rx-metric-value">{escape(value)}</div>
            <div class="rx-metric-note">{escape(note)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def feature_card(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="rx-card">
            <h3>{escape(title)}</h3>
            <p>{escape(body)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(title: str, subtitle: str = "") -> None:
    st.markdown(
        f"""
        <div class="rx-section">
            <h2>{escape(title)}</h2>
            <p>{escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def info_panel(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="rx-panel">
            <h3 style="margin:0 0 .55rem;color:var(--rx-text);">{escape(title)}</h3>
            <p style="margin:0;color:var(--rx-muted);line-height:1.6;">{escape(body)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_row(label: str, value: str, detail: str = "") -> None:
    st.markdown(
        f"""
        <div class="rx-status">
            <div>
                <strong>{escape(label)}</strong><br>
                <span>{escape(detail)}</span>
            </div>
            <span class="rx-pill">{escape(value)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def plot_layout(fig: go.Figure, height: int = 420) -> go.Figure:
    font_color = st.session_state.get("_plot_font_color", "#f8fafc")
    grid_color = st.session_state.get("_plot_grid_color", "rgba(148, 163, 184, 0.22)")
    fig.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=48, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Arial, sans-serif", size=13, color=font_color),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor=grid_color, zerolinecolor=grid_color, linecolor=grid_color)
    fig.update_yaxes(gridcolor=grid_color, zerolinecolor=grid_color, linecolor=grid_color)
    fig.update_coloraxes(colorbar=dict(tickfont=dict(color=font_color), title_font_color=font_color))
    return fig


def target_distribution(df: pd.DataFrame) -> pd.Series:
    return df[TARGET_COLUMN].value_counts().sort_index()


def numeric_columns(df: pd.DataFrame) -> List[str]:
    return df.select_dtypes(include=[np.number]).columns.tolist()


def categorical_columns(df: pd.DataFrame) -> List[str]:
    return df.select_dtypes(exclude=[np.number]).columns.tolist()


def class_color_sequence(classes: Iterable[str]) -> List[str]:
    return [DRUG_COLORS.get(str(label), "#14b8a6") for label in classes]


def build_hero(df: pd.DataFrame, model: Any) -> None:
    classes = model_classes(model) or sorted(df[TARGET_COLUMN].dropna().astype(str).unique())
    hero_stats = [
        ("Records", f"{len(df):,}", "Validated patient profiles"),
        ("Classes", f"{len(classes)}", "Drug output categories"),
        ("Features", f"{len(FEATURE_COLUMNS)}", "Clinical input signals"),
    ]
    stat_html = "".join(
        f"""
        <div class="rx-status">
            <div>
                <strong>{escape(label)}</strong><br>
                <span>{escape(note)}</span>
            </div>
            <span class="rx-pill">{escape(value)}</span>
        </div>
        """
        for label, value, note in hero_stats
    )
    st.markdown(
        f"""
        <div class="rx-hero">
            <div class="rx-hero-grid">
                <div>
                    <div class="rx-eyebrow">{escape(PROJECT["domain"])} Clinical Intelligence</div>
                    <h1>{escape(PROJECT["subtitle"])}</h1>
                    <p>{escape(PROJECT["description"])}</p>
                    <div style="margin-top:1rem;display:flex;flex-wrap:wrap;gap:.55rem;">
                        <span class="rx-pill">Target: {escape(PROJECT["target"])}</span>
                        <span class="rx-pill">Model: sklearn Pipeline</span>
                        <span class="rx-pill">Decision Support</span>
                    </div>
                </div>
                <div class="rx-hero-panel">{stat_html}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def home_page(df: pd.DataFrame, model: Any, data_path: str, model_path: str) -> None:
    build_hero(df, model)

    counts = target_distribution(df)
    high_bp_rate = (df["BP"].astype(str).str.upper() == "HIGH").mean() * 100
    high_chol_rate = (df["Cholesterol"].astype(str).str.upper() == "HIGH").mean() * 100
    avg_na = df["Na_to_K"].mean()
    dominant_class = counts.idxmax()

    section_header("Executive Snapshot", "Live project metrics from the bundled drug classification dataset.")
    cols = st.columns(4)
    with cols[0]:
        metric_card("Patient Records", f"{len(df):,}", "Training dataset size", "#14b8a6")
    with cols[1]:
        metric_card("High BP Share", f"{high_bp_rate:.1f}%", "Patients marked HIGH", "#ef4444")
    with cols[2]:
        metric_card("Avg Na/K Ratio", f"{avg_na:.2f}", "Sodium to potassium signal", "#f59e0b")
    with cols[3]:
        metric_card("Dominant Drug", dominant_class, f"{counts.max()} records", "#2563eb")

    section_header("Platform Highlights", "A SaaS-style clinical analytics layer around the trained ML pipeline.")
    cards = st.columns(3)
    with cards[0]:
        feature_card(
            "Dynamic Patient Intake",
            "Input controls are generated from dataset features and aligned to the pipeline schema before prediction.",
        )
    with cards[1]:
        feature_card(
            "Clinical Confidence Layer",
            "Prediction probabilities, gauge views, status indicators, and class-level recommendations are shown together.",
        )
    with cards[2]:
        feature_card(
            "Model Governance",
            "Performance, confusion matrix, ROC curves, and feature importance are available for transparent review.",
        )

    left, right = st.columns([1.12, 0.88])
    with left:
        section_header("Drug Mix Overview", "Class distribution across the reference dataset.")
        drug_counts = counts.rename_axis("Drug").reset_index(name="Records")
        fig = px.bar(
            drug_counts,
            x="Drug",
            y="Records",
            color="Drug",
            color_discrete_map=DRUG_COLORS,
            text_auto=True,
        )
        fig.update_traces(marker_line_width=0, textposition="outside")
        st.plotly_chart(plot_layout(fig, 390), width="stretch")

    with right:
        section_header("Technology Stack", "Production-focused components used by the app.")
        for label, value, detail in [
            ("Frontend", "Streamlit", "Wide responsive dashboard"),
            ("Charts", "Plotly", "Interactive analytics and gauges"),
            ("ML Runtime", "scikit-learn", "Serialized preprocessing pipeline"),
            ("Data Layer", "Pandas", "CSV loading and profiling"),
            ("Model Asset", Path(model_path).name, "Loaded with pickle"),
            ("Dataset Asset", Path(data_path).name, "Bundled deployment CSV"),
        ]:
            status_row(label, value, detail)


def default_value_for(column: str, df: pd.DataFrame) -> Any:
    series = df[column].dropna()
    if column == "BP":
        return "NORMAL" if "NORMAL" in set(series.astype(str)) else series.mode().iloc[0]
    if pd.api.types.is_integer_dtype(series):
        return int(round(float(series.median())))
    if pd.api.types.is_numeric_dtype(series):
        return float(series.median())
    return str(series.mode().iloc[0])


def initialize_prediction_state(df: pd.DataFrame, features: List[str]) -> None:
    return None


def reset_prediction_state(df: pd.DataFrame, features: List[str]) -> None:
    for feature in features:
        st.session_state[f"input_{feature}"] = default_value_for(feature, df)
    st.session_state.pop("latest_prediction", None)


def render_feature_widget(feature: str, df: pd.DataFrame) -> Any:
    series = df[feature].dropna()
    key = f"input_{feature}"

    if pd.api.types.is_integer_dtype(series):
        min_value = int(series.min())
        max_value = int(series.max())
        if key in st.session_state:
            return st.slider(feature, min_value, max_value, step=1, key=key)
        default = int(round(float(default_value_for(feature, df))))
        return st.slider(feature, min_value, max_value, default, step=1, key=key)

    if pd.api.types.is_float_dtype(series) or pd.api.types.is_numeric_dtype(series):
        min_value = float(series.min())
        max_value = float(series.max())
        if key in st.session_state:
            return st.slider(
                feature,
                min_value,
                max_value,
                step=0.1 if max_value - min_value > 1 else 0.01,
                format="%.3f",
                key=key,
            )
        default = float(default_value_for(feature, df))
        step = 0.1 if max_value - min_value > 1 else 0.01
        return st.slider(
            feature,
            min_value,
            max_value,
            min(max(default, min_value), max_value),
            step=step,
            format="%.3f",
            key=key,
        )

    options = sorted(series.astype(str).unique().tolist())
    preferred_orders = {
        "Sex": ["F", "M"],
        "BP": ["LOW", "NORMAL", "HIGH"],
        "Cholesterol": ["NORMAL", "HIGH"],
    }
    if feature in preferred_orders:
        ordered = [value for value in preferred_orders[feature] if value in options]
        ordered.extend([value for value in options if value not in ordered])
        options = ordered
    if key in st.session_state:
        return st.selectbox(feature, options, key=key)
    default = str(default_value_for(feature, df))
    index = options.index(default) if default in options else 0
    return st.selectbox(feature, options, index=index, key=key)


def collect_inputs(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    row = {}
    for feature in features:
        row[feature] = st.session_state.get(f"input_{feature}", default_value_for(feature, df))
    input_df = pd.DataFrame([row])
    for feature in features:
        if feature in df.columns and pd.api.types.is_numeric_dtype(df[feature]):
            input_df[feature] = pd.to_numeric(input_df[feature], errors="coerce")
    return input_df[features]


def prediction_status(confidence: Optional[float]) -> Tuple[str, str, str]:
    if confidence is None or np.isnan(confidence):
        return "Review", "Probability unavailable", "#f59e0b"
    if confidence >= 0.85:
        return "Ready for clinical review", "High model certainty", "#14b8a6"
    if confidence >= 0.6:
        return "Needs validation", "Moderate model certainty", "#f59e0b"
    return "Escalate review", "Low model certainty", "#ef4444"


def confidence_gauge(confidence: Optional[float], label: str = "Confidence Score") -> go.Figure:
    value = 0.0 if confidence is None or np.isnan(confidence) else confidence * 100
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"suffix": "%", "font": {"size": 34}},
            title={"text": label, "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": "#14b8a6"},
                "bgcolor": "rgba(255,255,255,0.06)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 60], "color": "rgba(239, 68, 68, 0.22)"},
                    {"range": [60, 85], "color": "rgba(245, 158, 11, 0.24)"},
                    {"range": [85, 100], "color": "rgba(20, 184, 166, 0.24)"},
                ],
            },
        )
    )
    return plot_layout(fig, 310)


def probability_chart(classes: List[str], probabilities: Optional[np.ndarray]) -> Optional[go.Figure]:
    if probabilities is None or probabilities.size == 0:
        return None
    probs = probabilities[0]
    if len(classes) != len(probs):
        classes = [f"Class {idx + 1}" for idx in range(len(probs))]
    chart_df = pd.DataFrame({"Drug": classes, "Probability": probs})
    chart_df = chart_df.sort_values("Probability", ascending=False)
    fig = px.bar(
        chart_df,
        x="Drug",
        y="Probability",
        color="Drug",
        color_discrete_map=DRUG_COLORS,
        text=chart_df["Probability"].map(lambda value: f"{value:.1%}"),
    )
    fig.update_yaxes(tickformat=".0%", range=[0, max(1.0, float(chart_df["Probability"].max()) * 1.15)])
    fig.update_traces(textposition="outside", marker_line_width=0)
    return plot_layout(fig, 360)


def make_prediction(model: Any, input_df: pd.DataFrame) -> Dict[str, Any]:
    prediction = str(model.predict(input_df)[0])
    probabilities = predict_probability(model, input_df)
    classes = model_classes(model)
    confidence: Optional[float] = None
    if probabilities is not None and probabilities.size:
        if classes and prediction in classes:
            confidence = float(probabilities[0][classes.index(prediction)])
        else:
            confidence = float(np.max(probabilities[0]))
    return {
        "prediction": prediction,
        "probabilities": probabilities,
        "classes": classes,
        "confidence": confidence,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }


def build_report_payload(input_df: pd.DataFrame, result: Dict[str, Any]) -> bytes:
    probabilities = result.get("probabilities")
    classes = result.get("classes") or []
    prob_map = {}
    if probabilities is not None and len(classes) == probabilities.shape[1]:
        prob_map = {label: float(probabilities[0][idx]) for idx, label in enumerate(classes)}
    payload = {
        "project": PROJECT["title"],
        "generated_at": result.get("timestamp"),
        "prediction": result.get("prediction"),
        "confidence": result.get("confidence"),
        "input": input_df.iloc[0].to_dict(),
        "probabilities": prob_map,
        "recommendations": DRUG_RECOMMENDATIONS.get(result.get("prediction"), []),
        "disclaimer": "Decision-support output only. A licensed clinician must validate all treatment decisions.",
    }
    return json.dumps(payload, indent=2).encode("utf-8")


def prediction_page(df: pd.DataFrame, model: Any) -> None:
    features = model_feature_names(model, df)
    initialize_prediction_state(df, features)

    section_header("Prediction", "Patient profile intake with model confidence, probability bands, and clinical review signals.")

    top_cols = st.columns([0.76, 0.24])
    with top_cols[0]:
        st.markdown(
            """
            <div class="rx-alert">
                This dashboard is a clinical decision-support prototype. It does not replace professional diagnosis,
                prescribing judgement, or institution-approved medical protocols.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with top_cols[1]:
        if st.button("Reset Inputs", width="stretch"):
            reset_prediction_state(df, features)
            st.rerun()

    input_cols = st.columns(2)
    for index, feature in enumerate(features):
        with input_cols[index % 2]:
            render_feature_widget(feature, df)

    input_df = collect_inputs(df, features)

    preview_cols = st.columns([0.65, 0.35])
    with preview_cols[0]:
        st.dataframe(input_df, width="stretch", hide_index=True)
    with preview_cols[1]:
        st.markdown(
            f"""
            <div class="rx-panel">
                <h3 style="margin:0 0 .55rem;color:var(--rx-text);">Feature Alignment</h3>
                <p style="margin:0;color:var(--rx-muted);line-height:1.55;">
                    {len(features)} model-ready fields are ordered exactly as the trained pipeline expects.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    predict_clicked = st.button("Predict Drug Class", type="primary", width="stretch")
    if predict_clicked:
        try:
            st.session_state["latest_prediction"] = make_prediction(model, input_df)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    result = st.session_state.get("latest_prediction")
    if not result:
        return

    prediction = result["prediction"]
    confidence = result.get("confidence")
    status, detail, color = prediction_status(confidence)
    confidence_text = "Unavailable" if confidence is None else f"{confidence:.1%}"

    section_header("Prediction Result", "Classification output with confidence distribution and recommended review actions.")
    cols = st.columns(4)
    with cols[0]:
        metric_card("Predicted Drug", prediction, "Primary model output", DRUG_COLORS.get(prediction, "#14b8a6"))
    with cols[1]:
        metric_card("Confidence", confidence_text, detail, color)
    with cols[2]:
        metric_card("Status", status, "Clinical workflow signal", color)
    with cols[3]:
        metric_card("Generated", result["timestamp"].split("T")[-1], "Local session time", "#2563eb")

    left, right = st.columns([0.42, 0.58])
    with left:
        st.plotly_chart(confidence_gauge(confidence), width="stretch")
    with right:
        fig = probability_chart(result.get("classes", []), result.get("probabilities"))
        if fig is not None:
            st.plotly_chart(fig, width="stretch")
        else:
            info_panel("Probability Visualization", "The loaded model does not expose probability or decision scores.")

    recs = DRUG_RECOMMENDATIONS.get(prediction, ["Clinician review is required before operational use."])
    rec_cols = st.columns(3)
    for idx, recommendation in enumerate(recs[:3]):
        with rec_cols[idx]:
            feature_card(f"Recommendation {idx + 1}", recommendation)

    st.download_button(
        "Download Prediction Report",
        data=build_report_payload(input_df, result),
        file_name=f"rxinsight_prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
        mime="application/json",
        width="stretch",
    )


def analytics_page(df: pd.DataFrame) -> None:
    section_header("Analytics Dashboard", "Interactive population, category, and distribution analysis for the drug dataset.")

    counts = target_distribution(df)
    cols = st.columns(5)
    with cols[0]:
        metric_card("Rows", f"{df.shape[0]:,}", "Patient profiles", "#14b8a6")
    with cols[1]:
        metric_card("Columns", df.shape[1], "Dataset fields", "#2563eb")
    with cols[2]:
        metric_card("Avg Age", f"{df['Age'].mean():.1f}", "Years", "#7c3aed")
    with cols[3]:
        metric_card("Na/K Max", f"{df['Na_to_K'].max():.2f}", "Highest ratio", "#f59e0b")
    with cols[4]:
        metric_card("Top Class", counts.idxmax(), f"{counts.max()} records", "#ef4444")

    row1 = st.columns([0.48, 0.52])
    with row1[0]:
        fig = px.pie(
            values=counts.values,
            names=counts.index,
            hole=0.52,
            color=counts.index,
            color_discrete_map=DRUG_COLORS,
            title="Drug Class Share",
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(plot_layout(fig, 430), width="stretch")

    with row1[1]:
        fig = px.histogram(
            df,
            x="Age",
            color=TARGET_COLUMN,
            marginal="box",
            nbins=18,
            barmode="overlay",
            color_discrete_map=DRUG_COLORS,
            title="Age Distribution by Drug",
        )
        fig.update_traces(opacity=0.78)
        st.plotly_chart(plot_layout(fig, 430), width="stretch")

    row2 = st.columns(2)
    with row2[0]:
        fig = px.box(
            df,
            x=TARGET_COLUMN,
            y="Na_to_K",
            color=TARGET_COLUMN,
            points="all",
            color_discrete_map=DRUG_COLORS,
            title="Na_to_K Distribution by Drug",
        )
        st.plotly_chart(plot_layout(fig, 430), width="stretch")

    with row2[1]:
        fig = px.scatter(
            df,
            x="Age",
            y="Na_to_K",
            color=TARGET_COLUMN,
            symbol="BP",
            size=np.clip(df["Na_to_K"], 6, None),
            color_discrete_map=DRUG_COLORS,
            title="Age vs Na_to_K Clinical Map",
        )
        st.plotly_chart(plot_layout(fig, 430), width="stretch")

    row3 = st.columns(2)
    with row3[0]:
        bp_table = pd.crosstab(df["BP"], df[TARGET_COLUMN]).reset_index()
        bp_long = bp_table.melt(id_vars="BP", var_name="Drug", value_name="Records")
        fig = px.bar(
            bp_long,
            x="BP",
            y="Records",
            color="Drug",
            barmode="group",
            color_discrete_map=DRUG_COLORS,
            title="Blood Pressure Category Analysis",
        )
        st.plotly_chart(plot_layout(fig, 410), width="stretch")

    with row3[1]:
        chol_table = pd.crosstab(df["Cholesterol"], df[TARGET_COLUMN]).reset_index()
        chol_long = chol_table.melt(id_vars="Cholesterol", var_name="Drug", value_name="Records")
        fig = px.bar(
            chol_long,
            x="Cholesterol",
            y="Records",
            color="Drug",
            barmode="group",
            color_discrete_map=DRUG_COLORS,
            title="Cholesterol Category Analysis",
        )
        st.plotly_chart(plot_layout(fig, 410), width="stretch")

    row4 = st.columns([0.42, 0.58])
    with row4[0]:
        corr = df[numeric_columns(df)].corr(numeric_only=True)
        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="Tealrose",
            title="Correlation Heatmap",
            aspect="auto",
        )
        st.plotly_chart(plot_layout(fig, 390), width="stretch")

    with row4[1]:
        age_curve = (
            df.groupby("Age", as_index=False)
            .agg(Patient_Count=(TARGET_COLUMN, "size"), Average_Na_to_K=("Na_to_K", "mean"))
            .sort_values("Age")
        )
        fig = px.line(
            age_curve,
            x="Age",
            y=["Patient_Count", "Average_Na_to_K"],
            markers=True,
            title="Age Trend: Volume and Na_to_K",
        )
        st.plotly_chart(plot_layout(fig, 390), width="stretch")


def outlier_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in numeric_columns(df):
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((df[column] < lower) | (df[column] > upper)).sum())
        rows.append(
            {
                "Column": column,
                "Q1": q1,
                "Q3": q3,
                "IQR": iqr,
                "Lower Bound": lower,
                "Upper Bound": upper,
                "Outliers": count,
                "Outlier Rate": count / max(len(df), 1),
            }
        )
    return pd.DataFrame(rows)


def data_insights_page(df: pd.DataFrame, data_path: str) -> None:
    section_header("Data Insights", "Quality checks, schema profiling, statistical summary, and outlier analysis.")

    missing_total = int(df.isna().sum().sum())
    duplicate_total = int(df.duplicated().sum())
    cols = st.columns(5)
    with cols[0]:
        metric_card("Rows", f"{df.shape[0]:,}", "Dataset shape", "#14b8a6")
    with cols[1]:
        metric_card("Columns", df.shape[1], "Dataset shape", "#2563eb")
    with cols[2]:
        metric_card("Missing Values", missing_total, "Total null cells", "#f59e0b")
    with cols[3]:
        metric_card("Duplicates", duplicate_total, "Repeated records", "#ef4444")
    with cols[4]:
        metric_card("Target Classes", df[TARGET_COLUMN].nunique(), "Unique labels", "#7c3aed")

    tabs = st.tabs(["Quality", "Schema", "Statistics", "Outliers", "Sample"])

    with tabs[0]:
        left, right = st.columns(2)
        with left:
            missing = (
                df.isna()
                .sum()
                .reset_index()
                .rename(columns={"index": "Column", 0: "Missing Values"})
            )
            missing["Missing Rate"] = missing["Missing Values"] / max(len(df), 1)
            st.dataframe(missing, width="stretch", hide_index=True)
        with right:
            fig = px.bar(
                missing,
                x="Column",
                y="Missing Values",
                text_auto=True,
                title="Missing Value Profile",
                color="Missing Values",
                color_continuous_scale="Tealrose",
            )
            st.plotly_chart(plot_layout(fig, 360), width="stretch")
        status_row("Source File", Path(data_path).name, data_path)

    with tabs[1]:
        schema = pd.DataFrame(
            {
                "Column": df.columns,
                "Data Type": [str(dtype) for dtype in df.dtypes],
                "Non Null": [int(df[column].notna().sum()) for column in df.columns],
                "Unique Values": [int(df[column].nunique(dropna=True)) for column in df.columns],
                "Role": [
                    "Target" if column == TARGET_COLUMN else "Input Feature"
                    for column in df.columns
                ],
            }
        )
        st.dataframe(schema, width="stretch", hide_index=True)

    with tabs[2]:
        st.dataframe(df.describe(include="all").transpose(), width="stretch")

    with tabs[3]:
        outliers = outlier_summary(df)
        left, right = st.columns([0.5, 0.5])
        with left:
            st.dataframe(
                outliers.assign(**{"Outlier Rate": outliers["Outlier Rate"].map(lambda x: f"{x:.1%}")}),
                width="stretch",
                hide_index=True,
            )
        with right:
            fig = px.bar(
                outliers,
                x="Column",
                y="Outliers",
                color="Outliers",
                text_auto=True,
                color_continuous_scale="Tealrose",
                title="IQR Outlier Counts",
            )
            st.plotly_chart(plot_layout(fig, 360), width="stretch")

    with tabs[4]:
        st.dataframe(df.head(50), width="stretch", hide_index=True)


def evaluate_model(model: Any, df: pd.DataFrame, features: List[str]) -> Dict[str, Any]:
    X = df[features]
    y = df[TARGET_COLUMN].astype(str)
    result: Dict[str, Any] = {}
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=RANDOM_STATE,
            stratify=y,
        )
        eval_model = clone(model)
        eval_model.fit(X_train, y_train)
        mode = "20% stratified holdout refit"
    except Exception as exc:
        X_test = X
        y_test = y
        eval_model = model
        mode = f"Full-data replay: {exc}"

    y_pred = pd.Series(eval_model.predict(X_test)).astype(str)
    y_test = pd.Series(y_test).astype(str).reset_index(drop=True)
    classes = model_classes(eval_model) or sorted(y.unique())
    probabilities = predict_probability(eval_model, X_test)

    result.update(
        {
            "mode": mode,
            "model": eval_model,
            "X_test": X_test,
            "y_test": y_test,
            "y_pred": y_pred,
            "classes": classes,
            "probabilities": probabilities,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
            "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
            "f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        }
    )
    return result


def multiclass_roc_figure(y_test: pd.Series, probabilities: Optional[np.ndarray], classes: List[str]) -> Optional[go.Figure]:
    if probabilities is None or len(classes) < 2 or probabilities.shape[1] != len(classes):
        return None

    y_bin = label_binarize(y_test, classes=classes)
    if y_bin.shape[1] == 1:
        return None

    fig = go.Figure()
    for idx, label in enumerate(classes):
        if len(np.unique(y_bin[:, idx])) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, idx], probabilities[:, idx])
        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{label} AUC {auc(fpr, tpr):.2f}",
                line=dict(width=3, color=DRUG_COLORS.get(label)),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Baseline",
            line=dict(color="rgba(148,163,184,0.75)", dash="dash"),
        )
    )
    fig.update_xaxes(title="False Positive Rate", range=[0, 1])
    fig.update_yaxes(title="True Positive Rate", range=[0, 1])
    fig.update_layout(title="Multiclass ROC Curve")
    return plot_layout(fig, 430)


def transformed_feature_names(model: Any) -> List[str]:
    if hasattr(model, "named_steps") and "preprocessor" in model.named_steps:
        preprocessor = model.named_steps["preprocessor"]
        if hasattr(preprocessor, "get_feature_names_out"):
            try:
                return [str(name) for name in preprocessor.get_feature_names_out()]
            except Exception:
                return FEATURE_COLUMNS
    return FEATURE_COLUMNS


def base_feature_name(transformed_name: str) -> str:
    cleaned = transformed_name.split("__", 1)[-1]
    for feature in FEATURE_COLUMNS:
        if cleaned == feature or cleaned.startswith(f"{feature}_"):
            return feature
    return cleaned


def feature_importance_frame(model: Any) -> pd.DataFrame:
    estimator = get_estimator(model)
    names = transformed_feature_names(model)

    values: Optional[np.ndarray] = None
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float)
        values = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)

    if values is None or len(values) != len(names):
        return pd.DataFrame()

    frame = pd.DataFrame(
        {
            "Transformed Feature": names,
            "Feature": [base_feature_name(name) for name in names],
            "Importance": values,
        }
    )
    aggregated = (
        frame.groupby("Feature", as_index=False)["Importance"]
        .sum()
        .sort_values("Importance", ascending=False)
    )
    if aggregated["Importance"].sum() > 0:
        aggregated["Importance"] = aggregated["Importance"] / aggregated["Importance"].sum()
    return aggregated


def performance_page(df: pd.DataFrame, model: Any) -> None:
    features = model_feature_names(model, df)
    evaluation = evaluate_model(model, df, features)

    section_header("Model Performance", "Classification quality, errors, ROC behavior, and feature influence.")
    cols = st.columns(4)
    with cols[0]:
        metric_card("Accuracy", f"{evaluation['accuracy']:.1%}", evaluation["mode"], "#14b8a6")
    with cols[1]:
        metric_card("Precision", f"{evaluation['precision']:.1%}", "Weighted average", "#2563eb")
    with cols[2]:
        metric_card("Recall", f"{evaluation['recall']:.1%}", "Weighted average", "#f59e0b")
    with cols[3]:
        metric_card("F1 Score", f"{evaluation['f1']:.1%}", "Weighted average", "#7c3aed")

    row1 = st.columns([0.48, 0.52])
    with row1[0]:
        labels = evaluation["classes"]
        cm = confusion_matrix(evaluation["y_test"], evaluation["y_pred"], labels=labels)
        fig = px.imshow(
            cm,
            x=labels,
            y=labels,
            text_auto=True,
            color_continuous_scale="Tealrose",
            labels=dict(x="Predicted", y="Actual", color="Count"),
            title="Confusion Matrix",
        )
        st.plotly_chart(plot_layout(fig, 430), width="stretch")

    with row1[1]:
        roc_fig = multiclass_roc_figure(
            evaluation["y_test"],
            evaluation["probabilities"],
            evaluation["classes"],
        )
        if roc_fig is not None:
            st.plotly_chart(roc_fig, width="stretch")
        else:
            info_panel("ROC Curve", "ROC visualization is unavailable because the loaded model does not expose class probabilities.")

    row2 = st.columns([0.52, 0.48])
    with row2[0]:
        importance = feature_importance_frame(evaluation["model"])
        if importance.empty:
            info_panel("Feature Importance", "Feature importance is unavailable for this estimator.")
        else:
            fig = px.bar(
                importance,
                x="Importance",
                y="Feature",
                orientation="h",
                color="Importance",
                color_continuous_scale="Tealrose",
                text=importance["Importance"].map(lambda value: f"{value:.1%}"),
                title="Aggregated Feature Importance",
            )
            fig.update_yaxes(categoryorder="total ascending")
            st.plotly_chart(plot_layout(fig, 430), width="stretch")

    with row2[1]:
        report_df = pd.DataFrame(
            {
                "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
                "Score": [
                    evaluation["accuracy"],
                    evaluation["precision"],
                    evaluation["recall"],
                    evaluation["f1"],
                ],
            }
        )
        fig = px.bar(
            report_df,
            x="Metric",
            y="Score",
            color="Metric",
            text=report_df["Score"].map(lambda value: f"{value:.1%}"),
            title="Performance Scorecard",
            color_discrete_sequence=["#14b8a6", "#2563eb", "#f59e0b", "#7c3aed"],
        )
        fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
        st.plotly_chart(plot_layout(fig, 430), width="stretch")


def about_page(df: pd.DataFrame, model: Any, data_path: str, model_path: str) -> None:
    section_header("About Project", "Healthcare-focused machine learning product for drug category classification.")

    cols = st.columns(3)
    with cols[0]:
        feature_card("Project Domain", "Healthcare analytics and clinical decision support for drug classification.")
    with cols[1]:
        feature_card("Prediction Target", "The target variable is Drug with five candidate medication categories.")
    with cols[2]:
        feature_card("ML Pipeline", "A serialized sklearn pipeline handles preprocessing and classification end to end.")

    left, right = st.columns([0.5, 0.5])
    with left:
        info_panel(
            "Dataset Information",
            (
                f"The bundled CSV contains {df.shape[0]} records and {df.shape[1]} columns. "
                "Inputs include Age, Sex, BP, Cholesterol, and Na_to_K. The output field is Drug."
            ),
        )
        info_panel(
            "Product Positioning",
            (
                "The interface is designed as an enterprise analytics layer: patient intake, "
                "prediction reports, population charts, model governance, and data quality checks."
            ),
        )
    with right:
        status_row("Algorithm Context", "SVM benchmark project", PROJECT["algorithm"])
        status_row("Model File", Path(model_path).name, model_path)
        status_row("Data File", Path(data_path).name, data_path)
        status_row("Feature Count", str(len(model_feature_names(model, df))), ", ".join(model_feature_names(model, df)))

    section_header("Responsible AI Notes", "Controls and disclosures for safer model use.")
    policy_cols = st.columns(3)
    with policy_cols[0]:
        feature_card("Human Oversight", "Every prediction is presented as a decision-support signal requiring clinician validation.")
    with policy_cols[1]:
        feature_card("Data Transparency", "The app exposes schema, missing values, duplicates, statistical summaries, and outlier rates.")
    with policy_cols[2]:
        feature_card("Model Transparency", "The performance page surfaces accuracy, precision, recall, F1, ROC, errors, and feature importance.")


def sidebar(df: pd.DataFrame, model: Any, data_path: str, model_path: str) -> Tuple[str, str]:
    with st.sidebar:
        st.markdown(
            f"""
            <div class="rx-brand">
                <div class="rx-brand-title">{escape(PROJECT["title"])}</div>
                <div class="rx-brand-subtitle">{escape(PROJECT["subtitle"])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        theme = st.segmented_control(
            "Theme",
            ["Dark", "Light"],
            default=st.session_state.get("theme", "Dark"),
            key="theme",
        )
        page = st.radio("Navigation", PAGE_OPTIONS, index=0)

        st.divider()
        classes = model_classes(model) or sorted(df[TARGET_COLUMN].dropna().astype(str).unique())
        st.caption("Operational Status")
        status_row("Model", "Online", Path(model_path).name)
        status_row("Dataset", f"{len(df):,} rows", Path(data_path).name)
        status_row("Classes", str(len(classes)), ", ".join(classes))

        st.divider()
        st.caption("Clinical Feature Set")
        for feature in model_feature_names(model, df):
            dtype = "numeric" if pd.api.types.is_numeric_dtype(df[feature]) else "category"
            st.markdown(f"<span class='rx-pill'>{escape(feature)}: {escape(dtype)}</span>", unsafe_allow_html=True)

    return page, theme or "Dark"


def render_app() -> None:
    try:
        df, data_path = load_dataset()
        model, model_path = load_model()
    except Exception as exc:
        apply_theme("Dark")
        st.error(f"Application startup failed: {exc}")
        st.stop()

    page, theme = sidebar(df, model, data_path, model_path)
    apply_theme(theme)

    if TARGET_COLUMN not in df.columns:
        st.error(f"Target column '{TARGET_COLUMN}' is missing from the dataset.")
        st.stop()

    missing_features = [feature for feature in model_feature_names(model, df) if feature not in df.columns]
    if missing_features:
        st.error(f"Missing model input features in dataset: {', '.join(missing_features)}")
        st.stop()

    if page == "Home":
        home_page(df, model, data_path, model_path)
    elif page == "Prediction":
        prediction_page(df, model)
    elif page == "Analytics Dashboard":
        analytics_page(df)
    elif page == "Data Insights":
        data_insights_page(df, data_path)
    elif page == "Model Performance":
        performance_page(df, model)
    elif page == "About Project":
        about_page(df, model, data_path, model_path)


if __name__ == "__main__":
    render_app()

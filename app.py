# ============================================================
# ECOMMERCE DEMAND FORECASTING SYSTEM
# AI-Powered Sales Prediction Platform
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
import io
from datetime import datetime

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="DemandIQ | AI Forecasting",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@600;700;800&display=swap&font-display=swap');

:root {
    --accent:   #6366f1;
    --teal:     #14b8a6;
    --amber:    #f59e0b;
    --red:      #ef4444;
    --blue:     #3b82f6;
    --pink:     #ec4899;
    --text:     #1e293b;
    --muted:    #64748b;
    --border:   rgba(15,23,42,0.08);
    --card-bg:  #ffffff;
    --shadow:   0 4px 20px rgba(31,41,87,0.07);
    --radius:   14px;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
    text-rendering: optimizeLegibility;
}

/* Fix blurry elements on high-DPI screens */
* { box-sizing: border-box; }
img, canvas, svg { image-rendering: -webkit-optimize-contrast; }

[data-testid="stAppViewContainer"], .stApp {
    background: linear-gradient(160deg,#f5f7ff 0%,#f4f6fc 50%,#f1fbf9 100%) !important;
}

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.5rem 2.5rem 3rem !important; }

h1,h2,h3,h4,h5,h6 {
    color: var(--text) !important;
    font-family: 'Space Grotesk', sans-serif !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#1e1b4b 0%,#312e81 55%,#3730a3 100%) !important;
}
[data-testid="stSidebar"] * { color: #e9e8ff !important; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.12) !important; }
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background: rgba(255,255,255,0.06) !important;
    border: 1px dashed rgba(255,255,255,0.25) !important;
    border-radius: var(--radius) !important;
}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
    background: rgba(255,255,255,0.12) !important;
    border: 1px solid rgba(255,255,255,0.25) !important;
    color: #fff !important;
}
[data-testid="stSidebar"] .stRadio > div > label {
    padding: 0.4rem 0.7rem;
    border-radius: 10px;
    transition: background 0.15s;
}
[data-testid="stSidebar"] .stRadio > div > label:hover {
    background: rgba(255,255,255,0.08);
}

/* KPI Cards */
.kpi-card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.15rem 1.4rem;
    box-shadow: var(--shadow);
    position: relative;
    overflow: hidden;
    transition: transform 0.2s, box-shadow 0.2s;
}
.kpi-card:hover { transform: translateY(-3px); box-shadow: 0 10px 28px rgba(31,41,87,0.12); }
.kpi-card::before {
    content:''; position:absolute; top:0; left:0; right:0; height:4px;
    border-radius: var(--radius) var(--radius) 0 0;
}
.kpi-card.purple::before { background: linear-gradient(90deg,#6366f1,#a78bfa); }
.kpi-card.teal::before   { background: linear-gradient(90deg,#14b8a6,#5eead4); }
.kpi-card.amber::before  { background: linear-gradient(90deg,#f59e0b,#fde047); }
.kpi-card.red::before    { background: linear-gradient(90deg,#ef4444,#fb7185); }
.kpi-card.blue::before   { background: linear-gradient(90deg,#3b82f6,#7dd3fc); }
.kpi-card.pink::before   { background: linear-gradient(90deg,#ec4899,#f9a8d4); }
.kpi-label { font-size:0.68rem; font-weight:700; letter-spacing:0.07em;
             text-transform:uppercase; color:var(--muted); margin-bottom:0.35rem; }
.kpi-value { font-family:'Space Grotesk',sans-serif; font-size:1.75rem;
             font-weight:800; color:var(--text); line-height:1.15;
             word-break: break-word; }
.kpi-sub   { font-size:0.72rem; color:var(--muted); margin-top:0.3rem; line-height:1.3; }

/* Section header */
.section-header {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin: 1.6rem 0 0.9rem;
    padding-bottom: 0.55rem;
    border-bottom: 2px solid var(--border);
    line-height: 1;
}
.section-header h2 {
    font-size: 1.15rem;
    font-weight: 800;
    margin: 0;
    padding: 0;
    line-height: 1.2;
    color: var(--text) !important;
    vertical-align: middle;
}
.section-badge {
    font-size:0.62rem; font-weight:800; letter-spacing:0.06em;
    text-transform:uppercase; padding:0.22rem 0.6rem; border-radius:99px;
}
.badge-purple { background:rgba(99,102,241,0.12); color:#4f46e5; }
.badge-teal   { background:rgba(20,184,166,0.14);  color:#0f766e; }
.badge-amber  { background:rgba(245,158,11,0.14);  color:#b45309; }

/* Glass panels */
.glass-panel {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.2rem 1.4rem;
    box-shadow: var(--shadow);
    margin-bottom: 1rem;
}

/* Insight cards */
.insight-card {
    background: rgba(99,102,241,0.06);
    border: 1px solid rgba(99,102,241,0.16);
    border-left: 4px solid var(--accent);
    border-radius: var(--radius);
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.65rem;
    font-size: 0.88rem;
    line-height: 1.6;
    color: var(--text) !important;
}
.insight-card.teal  { background:rgba(20,184,166,0.07);  border-left-color:var(--teal);  border-color:rgba(20,184,166,0.2); }
.insight-card.amber { background:rgba(245,158,11,0.08);  border-left-color:var(--amber); border-color:rgba(245,158,11,0.22); }

/* Prediction box */
.pred-result {
    background: linear-gradient(135deg,rgba(99,102,241,0.10),rgba(20,184,166,0.08));
    border: 1px solid rgba(99,102,241,0.25);
    border-radius: var(--radius);
    padding: 2rem;
    text-align: center;
    box-shadow: var(--shadow);
}
.pred-number {
    font-family:'Space Grotesk',sans-serif;
    font-size:3.2rem; font-weight:800;
    background:linear-gradient(135deg,#6366f1,#14b8a6);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
}

/* Hero bar */
.hero-bar {
    background: linear-gradient(135deg,rgba(99,102,241,0.09),rgba(20,184,166,0.07));
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.4rem 2rem;
    margin-bottom: 1.5rem;
    display: flex; align-items:center; justify-content:space-between;
    box-shadow: var(--shadow);
}
.hero-title { font-family:'Space Grotesk',sans-serif; font-size:1.45rem; font-weight:800; }
.hero-sub   { font-size:0.8rem; color:var(--muted); margin-top:0.2rem; }
.status-dot {
    width:8px; height:8px; border-radius:50%;
    background:var(--teal); display:inline-block; margin-right:5px;
    animation: pulse 2s infinite;
}
@keyframes pulse {
    0%,100% { box-shadow:0 0 0 0 rgba(20,184,166,0.45); }
    50%      { box-shadow:0 0 0 6px rgba(20,184,166,0); }
}

/* Widgets */
.stSelectbox label, .stSlider label, .stNumberInput label,
.stMultiSelect label, .stRadio label, .stFileUploader label {
    color: var(--muted) !important; font-size:0.82rem !important; font-weight:600 !important;
}
div[data-baseweb="select"] > div {
    background:#fff !important; border:1px solid var(--border) !important;
    border-radius:10px !important; color:var(--text) !important;
}
ul[data-baseweb="menu"] { background:#fff !important; }
ul[data-baseweb="menu"] li { color:var(--text) !important; }
[data-testid="stNumberInput"] input, [data-testid="stTextInput"] input {
    background:#fff !important; border:1px solid var(--border) !important;
    color:var(--text) !important; border-radius:10px !important;
}

/* Buttons */
.stButton > button {
    background:linear-gradient(135deg,#6366f1,#4f46e5);
    border:none; border-radius:10px; color:#fff !important;
    font-weight:700; font-size:0.88rem; padding:0.55rem 1.4rem;
    box-shadow:0 4px 12px rgba(99,102,241,0.28);
    transition:all 0.2s;
}
.stButton > button:hover { background:linear-gradient(135deg,#818cf8,#6366f1); transform:translateY(-2px); }
.stDownloadButton > button {
    background:linear-gradient(135deg,#14b8a6,#0d9488);
    border:none; border-radius:10px; color:#fff !important;
    font-weight:700; font-size:0.85rem; padding:0.5rem 1.2rem;
    box-shadow:0 4px 12px rgba(20,184,166,0.25);
    transition:all 0.2s;
}
.stDownloadButton > button:hover { background:linear-gradient(135deg,#2dd4bf,#14b8a6); transform:translateY(-2px); }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap:0.3rem; border-bottom:2px solid var(--border); }
button[data-baseweb="tab"] { color:var(--muted) !important; font-weight:600 !important; font-size:0.88rem !important; }
button[data-baseweb="tab"][aria-selected="true"] { color:var(--accent) !important; }
div[data-baseweb="tab-highlight"] { background:var(--accent) !important; height:3px !important; }

/* Dataframe */
[data-testid="stDataFrame"] { border:1px solid var(--border) !important; border-radius:var(--radius) !important; overflow:hidden; }
[data-testid="stMetricValue"] { color:var(--text) !important; }
.stAlert { border-radius:var(--radius) !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
COLOR_SEQ = ["#6366f1","#14b8a6","#f59e0b","#ef4444","#3b82f6",
             "#ec4899","#8b5cf6","#10b981","#f97316","#06b6d4"]

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color="#64748b", size=12),
    xaxis=dict(gridcolor="rgba(15,23,42,0.06)", linecolor="rgba(15,23,42,0.12)"),
    yaxis=dict(gridcolor="rgba(15,23,42,0.06)", linecolor="rgba(15,23,42,0.12)"),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#475569")),
    margin=dict(l=10, r=10, t=40, b=10),
)

# Use this config dict in every st.plotly_chart call to prevent blurry charts
PLOTLY_CONFIG = dict(
    displayModeBar=False,
    responsive=True,
    toImageButtonOptions=dict(scale=2),   # crisp PNG export
)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def apply_theme(fig, title=""):
    fig.update_layout(**PLOTLY_LAYOUT,
        title=dict(text=title, font=dict(family="Space Grotesk", size=14, color="#1e293b")))
    return fig

def kpi(label, value, sub="", color="purple"):
    return f"""<div class="kpi-card {color}">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub">{sub}</div>
    </div>"""

def section(icon, title, badge="", badge_cls="badge-purple"):
    b = f'<span class="section-badge {badge_cls}">{badge}</span>' if badge else ""
    return f"""<div class="section-header">
        <span style="font-size:1.15rem">{icon}</span>
        <h2>{title}</h2>{b}
    </div>"""

def insight(text, color=""):
    return f'<div class="insight-card {color}">{text}</div>'

def to_csv(df):
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()

# ─────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data(file):
    df = pd.read_csv(file)

    # Optimize memory: downcast numerics early
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="float")
    for col in df.select_dtypes(include=["int64"]).columns:
        if df[col].isna().sum() == 0:   # only downcast if no NaNs (pandas 3.x safe)
            df[col] = pd.to_numeric(df[col], downcast="integer")

    original_cols = df.columns.tolist()

    # Detect & parse date columns — robust multi-format detection
    date_col = None
    for col in df.columns:
        col_dtype = df[col].dtype
        # Try object columns with date-like strings
        if col_dtype == object:
            sample_val = str(df[col].dropna().iloc[0]) if df[col].notna().any() else ""
            has_date_chars = any(c in sample_val for c in ["/", "-", "T", " "]) and any(c.isdigit() for c in sample_val)
            if not has_date_chars:
                continue
            try:
                parsed = pd.to_datetime(df[col], infer_datetime_format=True, errors="coerce")
                if parsed.notna().mean() > 0.6:
                    df[col + "_parsed"] = parsed
                    df["_year"]      = parsed.dt.year
                    df["_month"]     = parsed.dt.month
                    df["_week_num"]  = parsed.dt.isocalendar().week.fillna(0).astype(int)
                    df["_dayofweek"] = parsed.dt.dayofweek
                    date_col = col
                    break
            except Exception:
                pass
        # Try numeric columns that could be year (e.g. 2020, 2021…)
        elif col_dtype in ["int32", "int64", "Int32", "Int64"] or str(col_dtype).startswith("int"):
            unique_vals = df[col].dropna().unique()
            if len(unique_vals) <= 20 and all(1990 <= v <= 2100 for v in unique_vals):
                # Looks like a year column — create synthetic date Jan-01 of that year
                df["_year"]     = df[col].astype(int)
                df["_month"]    = 1
                df["_week_num"] = 1
                df["_dayofweek"]= 0
                synth = pd.to_datetime(df[col].astype(str) + "-01-01", errors="coerce")
                df[col + "_parsed"] = synth
                date_col = col
                break

    # Auto-detect column roles
    target_kw  = ["units_sold","demand","sales","quantity","qty","orders","revenue"]
    id_kw      = ["id","key","code","sku","index","uuid"]

    target_col, id_cols, cat_cols, num_cols = None, [], [], []

    for col in df.columns:
        if col in [date_col, date_col + "_parsed" if date_col else None,
                   "_year","_month","_week_num","_dayofweek"]:
            continue
        cl = col.lower().replace(" ","_")
        if any(k in cl for k in target_kw) and target_col is None:
            target_col = col
        elif any(k in cl for k in id_kw) or df[col].nunique() == len(df):
            id_cols.append(col)
        elif df[col].dtype == object or df[col].nunique() < 30:
            cat_cols.append(col)
        else:
            num_cols.append(col)

    meta = dict(
        original_cols=original_cols,
        date_col=date_col,
        target_col=target_col,
        id_cols=id_cols,
        cat_cols=cat_cols,
        num_cols=num_cols,
    )
    return df, meta


@st.cache_data(show_spinner=False)
def train_model(_df, meta):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    target   = meta["target_col"]
    date_col = meta["date_col"]

    # Build drop list safely
    drop_cols = list(meta["id_cols"])
    if date_col:
        drop_cols.append(date_col)
        parsed_col = date_col + "_parsed"
        if parsed_col in _df.columns:
            drop_cols.append(parsed_col)

    df = _df.copy()

    # Remove top-1% outliers from target
    if target and target in df.columns:
        q99 = df[target].quantile(0.99)
        filtered = df[df[target] <= q99]
        if len(filtered) >= 10:
            df = filtered

    # One-hot encode categoricals
    for col in meta["cat_cols"]:
        if col in df.columns and col != target:
            dummies = pd.get_dummies(df[col], prefix=col, dtype=float)
            df = pd.concat([df, dummies], axis=1)
            drop_cols.append(col)

    # Carry time features
    for c in ["_year","_month","_week_num","_dayofweek"]:
        if c in _df.columns:
            df[c] = _df[c].values

    drop_cols = list(set(c for c in drop_cols if c in df.columns and c != target))

    X = df.drop(columns=drop_cols + ([target] if target in df.columns else []), errors="ignore")
    X = X.select_dtypes(include=[np.number]).fillna(0)
    y = df[target]

    if len(X) < 10 or X.shape[1] == 0:
        raise ValueError(
            "Not enough usable data. Need at least 10 rows and one numeric feature besides the target."
        )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(
        n_estimators=100,       # 150 → 100: faster training, minimal accuracy loss
        max_depth=20,           # Prevent overly deep trees (big speedup)
        max_features="sqrt",    # Default but explicit — faster splits
        min_samples_leaf=4,     # 2 → 4: less overfitting, faster
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    r2   = r2_score(y_test, y_pred)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mse  = float(mean_squared_error(y_test, y_pred))
    mask = y_test != 0
    mape = float(np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100) if mask.sum() > 0 else 0.0

    imp_df = pd.DataFrame({
        "Feature":    X.columns,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False).head(20).reset_index(drop=True)

    metrics   = dict(r2=r2, mae=mae, rmse=rmse, mse=mse, mape=mape)
    residuals = pd.Series(y_test.values - y_pred, name="Residuals")

    return model, X.columns.tolist(), metrics, imp_df, y_test.values, y_pred, residuals, X_test

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1rem 0 1.5rem'>
        <div style='font-size:2.4rem'>📦</div>
        <div style='font-family:Space Grotesk;font-size:1rem;font-weight:700;color:#c7d2fe;margin-top:0.4rem'>DemandIQ</div>
        <div style='font-size:0.68rem;color:#94a3b8'>AI Forecasting Platform</div>
    </div>
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader("📂 Upload Dataset (CSV)", type=["csv"])

    st.markdown("---")
    st.markdown("**🧭 Navigation**")
    SECTIONS = [
        "🏠 Overview", "📊 EDA & Visualizations", "🔗 Correlation Analysis",
        "🤖 Model Performance", "⭐ Feature Importance", "🔮 Forecasting",
        "📈 Advanced Analytics", "💡 Business Insights", "⬇️ Export"
    ]
    nav = st.radio("", SECTIONS, label_visibility="collapsed")

    st.markdown("---")
    _now = datetime.now().strftime('%b %d · %H:%M')
    st.markdown(f"""
    <div style='font-size:0.7rem;color:#94a3b8;text-align:center'>
        <span class='status-dot'></span>System Online &nbsp;·&nbsp;
        {_now}
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# LANDING — no file uploaded
# ─────────────────────────────────────────────
if uploaded is None:
    st.markdown("""
    <div class="hero-bar" style="justify-content:center;flex-direction:column;text-align:center;padding:4rem 2rem;margin-top:1rem">
        <div style='font-size:4rem'>📦</div>
        <div class="hero-title" style="font-size:1.7rem;margin-top:0.7rem">DemandIQ — AI Forecasting Platform</div>
        <div style='color:#64748b;font-size:0.92rem;max-width:500px;margin:0.7rem auto 0;line-height:1.7'>
            Upload your ecommerce CSV to launch the full analytics dashboard.
            Auto-detects columns, trains a Random Forest model, and generates insights instantly.
        </div>
        <div style='margin-top:1.4rem;display:flex;gap:0.6rem;justify-content:center;flex-wrap:wrap'>
            <span class="section-badge badge-purple">📊 Auto EDA</span>
            <span class="section-badge badge-teal">🤖 Random Forest</span>
            <span class="section-badge badge-amber">🔮 Live Predictions</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ─────────────────────────────────────────────
# LOAD + TRAIN
# ─────────────────────────────────────────────
with st.spinner("🔄 Loading & engineering features…"):
    df_raw, meta = load_data(uploaded)

target = meta["target_col"]
if not target:
    st.error("⚠️ Cannot detect a target column (units_sold / demand / sales / quantity). "
             "Please ensure your CSV has a recognisable sales column.")
    st.stop()

with st.spinner("🤖 Training model…"):
    try:
        model, feature_cols, metrics, imp_df, y_test, y_pred, residuals, X_test = train_model(df_raw, meta)
    except ValueError as e:
        st.error(f"⚠️ Model training failed: {e}")
        st.stop()

# ─────────────────────────────────────────────
# HERO BAR
# ─────────────────────────────────────────────
st.markdown(f"""
<div class="hero-bar">
    <div>
        <div class="hero-title">📦 Ecommerce Demand Forecasting</div>
        <div class="hero-sub">AI Platform · {datetime.now().strftime('%A, %B %d %Y')}</div>
    </div>
    <div style='text-align:right;font-size:0.75rem;color:#64748b'>
        <span class='status-dot'></span>Model Ready &nbsp;·&nbsp; Target: <b style='color:#1e293b'>{target}</b><br>
        <span style='margin-top:4px;display:block'>{df_raw.shape[0]:,} rows · {df_raw.shape[1]} cols</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════
# OVERVIEW
# ═══════════════════════════════════════════════════════
if nav == "🏠 Overview":
    st.markdown(section("🏠", "Executive Overview", "LIVE", "badge-teal"), unsafe_allow_html=True)

    c1,c2,c3,c4,c5,c6 = st.columns(6)
    with c1: st.markdown(kpi("Total Records",  f"{df_raw.shape[0]:,}",       "rows",             "purple"), unsafe_allow_html=True)
    with c2: st.markdown(kpi("Features",       f"{df_raw.shape[1]}",         "total columns",    "teal"),   unsafe_allow_html=True)
    with c3: st.markdown(kpi("Missing Values", f"{df_raw.isnull().sum().sum():,}", "all cols",   "amber"),  unsafe_allow_html=True)
    with c4: st.markdown(kpi("Duplicates",     f"{df_raw.duplicated().sum():,}", "duplicate rows","red"),   unsafe_allow_html=True)
    with c5:
        mem = df_raw.memory_usage(deep=True).sum() / 1024**2
        st.markdown(kpi("Memory", f"{mem:.1f} MB", "dataset size", "blue"), unsafe_allow_html=True)
    with c6: st.markdown(kpi("Model R²", f"{metrics['r2']:.3f}", "forecast accuracy", "pink"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if target in df_raw.columns:
        ts = df_raw[target]
        c1,c2,c3,c4 = st.columns(4)
        with c1: st.markdown(kpi("Avg Demand", f"{ts.mean():.1f}", f"mean {target}", "purple"), unsafe_allow_html=True)
        with c2: st.markdown(kpi("Max Demand", f"{int(ts.max()):,}", "peak value",   "teal"),   unsafe_allow_html=True)
        with c3: st.markdown(kpi("Min Demand", f"{int(ts.min()):,}", "lowest value", "amber"),  unsafe_allow_html=True)
        with c4: st.markdown(kpi("Std Dev",    f"{ts.std():.1f}",   "demand variance","blue"),  unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_a, col_b = st.columns([2, 1])
    with col_a:
        st.markdown("**📋 Dataset Preview**")
        st.dataframe(df_raw.head(50), use_container_width=True, height=300)
    with col_b:
        st.markdown("**🗂 Column Info**")
        info = df_raw.dtypes.reset_index()
        info.columns = ["Column","Type"]
        info["Type"]   = info["Type"].astype(str)
        info["Nulls"]  = df_raw.isnull().sum().values
        info["Unique"] = df_raw.nunique().values
        st.dataframe(info, use_container_width=True, height=300)

    st.markdown("**📐 Statistical Summary**")
    st.dataframe(df_raw.describe().T.round(3), use_container_width=True)

# ═══════════════════════════════════════════════════════
# EDA
# ═══════════════════════════════════════════════════════
elif nav == "📊 EDA & Visualizations":
    st.markdown(section("📊", "Exploratory Data Analysis", "AUTO-GENERATED", "badge-purple"), unsafe_allow_html=True)

    num_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()
    plot_num = [c for c in num_cols if c not in meta["id_cols"]]

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["📈 Distributions", "📦 Box & Violin", "🗺 Heatmap", "🔵 Scatter", "📉 Time Trends"])

    with tab1:
        if plot_num:
            st.caption(f"{len(plot_num)} numeric columns detected")
            for i in range(0, len(plot_num), 3):
                chunk = plot_num[i:i+3]
                cols  = st.columns(len(chunk))
                for j, col in enumerate(chunk):
                    with cols[j]:
                        # Sample large datasets for faster rendering
                        data = df_raw[col].dropna()
                        if len(data) > 5000:
                            data = data.sample(5000, random_state=42)
                        fig = go.Figure(go.Histogram(
                            x=data, nbinsx=40,
                            marker_color=COLOR_SEQ[j % len(COLOR_SEQ)],
                            opacity=0.85, name=col))
                        apply_theme(fig, col)
                        fig.update_layout(showlegend=False, height=240)
                        st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)

    with tab2:
        chosen = st.multiselect("Select columns", plot_num, default=plot_num[:min(4, len(plot_num))])
        if chosen:
            fig = go.Figure()
            for i, col in enumerate(chosen):
                fig.add_trace(go.Violin(
                    y=df_raw[col].dropna(), name=col,
                    box_visible=True, meanline_visible=True,
                    fillcolor=COLOR_SEQ[i % len(COLOR_SEQ)],
                    line_color="#1e293b", opacity=0.7))
            apply_theme(fig, "Violin + Box Plots")
            fig.update_layout(height=420)
            st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)

    with tab3:
        if len(plot_num) >= 2:
            # Sample for faster correlation calculation on large datasets
            _corr_df = df_raw[plot_num]
            if len(_corr_df) > 10000:
                _corr_df = _corr_df.sample(10000, random_state=42)
            corr = _corr_df.corr().round(2)
            fig = go.Figure(go.Heatmap(
                z=corr.values, x=corr.columns, y=corr.index,
                colorscale="RdBu", zmin=-1, zmax=1,
                text=corr.values.round(2), texttemplate="%{text}",
                textfont=dict(size=10), colorbar=dict(thickness=14)))
            apply_theme(fig, "Correlation Matrix")
            fig.update_layout(height=max(350, len(plot_num)*55))
            st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)
        else:
            st.info("Need at least 2 numeric columns for a heatmap.")

    with tab4:
        if len(plot_num) >= 2:
            c1, c2 = st.columns(2)
            x_axis = c1.selectbox("X axis", plot_num, index=0)
            y_axis = c2.selectbox("Y axis", plot_num, index=min(1, len(plot_num)-1))

            color_by = None
            if meta["cat_cols"]:
                cb = st.selectbox("Color by (optional)", ["None"] + meta["cat_cols"])
                if cb != "None":
                    color_by = cb

            sample = df_raw.sample(min(3000, len(df_raw)), random_state=42)
            fig = go.Figure()
            if color_by and color_by in sample.columns:
                for i, grp in enumerate(sample[color_by].dropna().unique()):
                    mask = sample[color_by] == grp
                    fig.add_trace(go.Scatter(
                        x=sample.loc[mask, x_axis], y=sample.loc[mask, y_axis],
                        mode="markers", name=str(grp),
                        marker=dict(color=COLOR_SEQ[i % len(COLOR_SEQ)], size=5, opacity=0.6)))
            else:
                fig.add_trace(go.Scatter(
                    x=sample[x_axis], y=sample[y_axis],
                    mode="markers",
                    marker=dict(color="#6366f1", size=5, opacity=0.55)))
                # numpy trendline — explicit .to_numpy() for numpy 2.x compatibility
                valid = sample[[x_axis, y_axis]].dropna()
                if len(valid) >= 2:
                    try:
                        xv = valid[x_axis].to_numpy(dtype=float)
                        yv = valid[y_axis].to_numpy(dtype=float)
                        z = np.polyfit(xv, yv, 1)
                        p = np.poly1d(z)
                        xl = np.linspace(xv.min(), xv.max(), 300)
                        fig.add_trace(go.Scatter(
                            x=xl, y=p(xl), mode="lines", name="Trend",
                            line=dict(color="#ef4444", width=2, dash="dash")))
                    except Exception:
                        pass   # skip trendline if data isn't suitable
            apply_theme(fig, f"{x_axis} vs {y_axis}")
            fig.update_layout(height=450, xaxis_title=x_axis, yaxis_title=y_axis)
            st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)
        else:
            st.info("Need at least 2 numeric columns for scatter plot.")

    with tab5:
        dc = meta.get("date_col")
        if dc and dc + "_parsed" in df_raw.columns:
            ts_df = df_raw.copy()
            ts_df["__date"] = ts_df[dc + "_parsed"]
            monthly = ts_df.groupby("__date")[target].sum().reset_index()
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=monthly["__date"], y=monthly[target],
                mode="lines+markers", name=target,
                line=dict(color="#6366f1", width=2.5),
                fill="tozeroy", fillcolor="rgba(99,102,241,0.08)"))
            apply_theme(fig, f"{target} Over Time")
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)
        else:
            st.info("ℹ️ No date column detected. Showing target distribution by row index instead.")
            sample_ts = df_raw[target].dropna().reset_index(drop=True)
            if len(sample_ts) > 2000:
                sample_ts = sample_ts.sample(2000, random_state=42).sort_index()
            fig = go.Figure(go.Scatter(
                x=sample_ts.index, y=sample_ts.values,
                mode="lines", name=target,
                line=dict(color="#6366f1", width=1.5),
                fill="tozeroy", fillcolor="rgba(99,102,241,0.07)"))
            apply_theme(fig, f"{target} — Row-by-Row Distribution")
            fig.update_layout(height=380, xaxis_title="Row Index", yaxis_title=target)
            st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)

        if meta["cat_cols"] and target in df_raw.columns:
            st.markdown("<br>", unsafe_allow_html=True)
            cat_sel = st.selectbox("Category breakdown", meta["cat_cols"])
            agg = df_raw.groupby(cat_sel)[target].mean().sort_values(ascending=False).head(20)
            fig2 = go.Figure(go.Bar(
                x=agg.index.astype(str), y=agg.values,
                marker_color=[COLOR_SEQ[i % len(COLOR_SEQ)] for i in range(len(agg))], text=agg.values.round(1), textposition="outside"))
            apply_theme(fig2, f"Avg {target} by {cat_sel}")
            fig2.update_layout(height=380, xaxis_tickangle=-35)
            st.plotly_chart(fig2, use_container_width=True, config=PLOTLY_CONFIG)

# ═══════════════════════════════════════════════════════
# CORRELATION
# ═══════════════════════════════════════════════════════
elif nav == "🔗 Correlation Analysis":
    st.markdown(section("🔗", "Correlation Analysis", "STATISTICAL", "badge-teal"), unsafe_allow_html=True)

    num_df = df_raw.select_dtypes(include=[np.number]).drop(
        columns=[c for c in meta["id_cols"] if c in df_raw.columns], errors="ignore")
    corr_full = num_df.corr()

    if target in corr_full.columns:
        target_corr = corr_full[target].drop(target).sort_values()
        col1, col2 = st.columns([1.2, 1])

        with col1:
            fig = go.Figure(go.Bar(
                x=target_corr.values, y=target_corr.index, orientation="h",
                marker_color=["#ef4444" if v < 0 else "#14b8a6" for v in target_corr.values],
                text=target_corr.values.round(3), textposition="outside"))
            apply_theme(fig, f"Correlation with {target}")
            fig.update_layout(height=420, xaxis=dict(range=[-1.1, 1.1]))
            st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)

        with col2:
            st.markdown("**🟢 Strong Positive**")
            pos = target_corr[target_corr > 0.2].sort_values(ascending=False)
            for feat, val in pos.items():
                st.markdown(insight(f"<b>{feat}</b> — +{val:.3f}: positively drives {target}.", "teal"), unsafe_allow_html=True)
            if pos.empty:
                st.markdown(insight("No strong positive correlations (> 0.2).", "teal"), unsafe_allow_html=True)

            st.markdown("**🔴 Strong Negative**")
            neg = target_corr[target_corr < -0.2].sort_values()
            for feat, val in neg.items():
                st.markdown(insight(f"<b>{feat}</b> — {val:.3f}: inversely drives {target}.", "amber"), unsafe_allow_html=True)
            if neg.empty:
                st.markdown(insight("No strong negative correlations (< -0.2).", "amber"), unsafe_allow_html=True)

    st.markdown("<br>**Full Correlation Matrix**", unsafe_allow_html=True)
    corr_r = corr_full.round(2)
    fig2 = go.Figure(go.Heatmap(
        z=corr_r.values, x=corr_r.columns, y=corr_r.index,
        colorscale="RdBu", zmin=-1, zmax=1,
        text=corr_r.values.round(2), texttemplate="%{text}",
        textfont=dict(size=9)))
    apply_theme(fig2, "Pairwise Feature Correlations")
    fig2.update_layout(height=max(350, len(corr_r)*50))
    st.plotly_chart(fig2, use_container_width=True, config=PLOTLY_CONFIG)

# ═══════════════════════════════════════════════════════
# MODEL PERFORMANCE
# ═══════════════════════════════════════════════════════
elif nav == "🤖 Model Performance":
    st.markdown(section("🤖", "Model Performance", "RANDOM FOREST", "badge-purple"), unsafe_allow_html=True)

    c1,c2,c3,c4,c5 = st.columns(5)
    with c1: st.markdown(kpi("R² Score", f"{metrics['r2']:.4f}",  "variance explained", "purple"), unsafe_allow_html=True)
    with c2: st.markdown(kpi("MAE",      f"{metrics['mae']:.2f}", "mean abs error",     "teal"),   unsafe_allow_html=True)
    with c3: st.markdown(kpi("MSE",      f"{metrics['mse']:.2f}", "mean sq error",      "amber"),  unsafe_allow_html=True)
    with c4: st.markdown(kpi("RMSE",     f"{metrics['rmse']:.2f}","root MSE",           "red"),    unsafe_allow_html=True)
    with c5: st.markdown(kpi("MAPE",     f"{metrics['mape']:.2f}%","mean abs % err",    "blue"),   unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    tab1, tab2, tab3 = st.tabs(["🎯 Actual vs Predicted", "📉 Residuals", "📊 Error Distribution"])

    rng = np.random.default_rng(42)
    idx = rng.choice(len(y_test), min(2000, len(y_test)), replace=False)

    with tab1:
        lo = min(float(y_pred.min()), float(y_test.min()))
        hi = max(float(y_pred.max()), float(y_test.max()))
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=y_pred[idx], y=y_test[idx], mode="markers", name="Predictions",
            marker=dict(color="#6366f1", size=5, opacity=0.5)))
        fig.add_trace(go.Scatter(
            x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect Fit",
            line=dict(color="#14b8a6", dash="dash", width=2)))
        apply_theme(fig, "Actual vs Predicted")
        fig.update_layout(height=420, xaxis_title="Predicted", yaxis_title="Actual")
        st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            fig2 = go.Figure(go.Scatter(
                x=y_pred[idx], y=residuals.values[idx], mode="markers",
                marker=dict(color="#f59e0b", size=4, opacity=0.5), name="Residuals"))
            fig2.add_hline(y=0, line=dict(color="#ef4444", dash="dash", width=1.5))
            apply_theme(fig2, "Residuals vs Predicted")
            fig2.update_layout(height=380, xaxis_title="Predicted", yaxis_title="Residual")
            st.plotly_chart(fig2, use_container_width=True, config=PLOTLY_CONFIG)
        with col2:
            fig3 = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(metrics["r2"] * 100, 2),
                title=dict(text="R² Score (%)", font=dict(color="#64748b")),
                number=dict(suffix="%", font=dict(color="#1e293b", size=30)),
                gauge=dict(
                    axis=dict(range=[0, 100]),
                    bar=dict(color="#6366f1"),
                    steps=[
                        dict(range=[0,  50], color="rgba(239,68,68,0.18)"),
                        dict(range=[50, 75], color="rgba(245,158,11,0.18)"),
                        dict(range=[75,100], color="rgba(20,184,166,0.18)"),
                    ],
                    threshold=dict(line=dict(color="#14b8a6", width=2), thickness=0.75, value=80)
                )
            ))
            fig3.update_layout(**PLOTLY_LAYOUT, height=380)
            st.plotly_chart(fig3, use_container_width=True, config=PLOTLY_CONFIG)

    with tab3:
        fig4 = go.Figure(go.Histogram(
            x=residuals.values, nbinsx=60,
            marker_color="#6366f1", opacity=0.8))
        apply_theme(fig4, "Residual Distribution")
        fig4.update_layout(height=380, xaxis_title="Residual", yaxis_title="Count")
        st.plotly_chart(fig4, use_container_width=True, config=PLOTLY_CONFIG)

# ═══════════════════════════════════════════════════════
# FEATURE IMPORTANCE
# ═══════════════════════════════════════════════════════
elif nav == "⭐ Feature Importance":
    st.markdown(section("⭐", "Feature Importance", "TOP 20", "badge-amber"), unsafe_allow_html=True)

    fig = go.Figure(go.Bar(
        x=imp_df["Importance"], y=imp_df["Feature"], orientation="h",
        marker=dict(
            color=imp_df["Importance"],
            colorscale=[[0,"#3b82f6"],[0.5,"#6366f1"],[1,"#14b8a6"]],
            showscale=True, colorbar=dict(thickness=12, title="Score")),
        text=imp_df["Importance"].round(4), textposition="outside"))
    apply_theme(fig, "Feature Importances (Random Forest)")
    fig.update_layout(height=max(400, len(imp_df)*28), yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)

    st.markdown("<br>**🧠 Top-5 Business Impact**", unsafe_allow_html=True)
    total_imp = imp_df["Importance"].sum()
    for _, row in imp_df.head(5).iterrows():
        pct = row["Importance"] / total_imp * 100
        st.markdown(insight(
            f"<b>{row['Feature']}</b> — importance {row['Importance']:.4f} "
            f"({pct:.1f}% of total). Changes here most strongly shift predicted {target}.", "teal"),
            unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════
# FORECASTING
# ═══════════════════════════════════════════════════════
elif nav == "🔮 Forecasting":
    st.markdown(section("🔮", "Demand Forecasting", "LIVE PREDICTION", "badge-purple"), unsafe_allow_html=True)

    st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
    st.markdown("**Configure input features to generate a demand prediction.**")

    input_vals    = {}
    ohe_prefix_map = {}

    for col in feature_cols:
        for cat in meta["cat_cols"]:
            if col.startswith(cat + "_"):
                ohe_prefix_map.setdefault(cat, []).append(col)

    native_feats = [c for c in feature_cols
                    if not any(c.startswith(cat + "_") for cat in meta["cat_cols"])
                    and c not in meta["id_cols"]]

    col_layout = st.columns(3)
    idx = 0

    for feat in native_feats:
        with col_layout[idx % 3]:
            mn  = float(X_test[feat].min())  if feat in X_test.columns else 0.0
            mx  = float(X_test[feat].max())  if feat in X_test.columns else 1000.0
            med = float(X_test[feat].median()) if feat in X_test.columns else (mn + mx) / 2
            step = max(1.0, round((mx - mn) / 100, 2))
            input_vals[feat] = st.number_input(feat, min_value=mn, max_value=mx, value=med, step=step)
        idx += 1

    for cat, dummy_cols in ohe_prefix_map.items():
        prefix = cat + "_"
        categories = [c.replace(prefix, "", 1) for c in dummy_cols]
        with col_layout[idx % 3]:
            chosen_cat = st.selectbox(cat, categories)
        for col in dummy_cols:
            input_vals[col] = 1.0 if col == prefix + chosen_cat else 0.0
        idx += 1

    st.markdown('</div>', unsafe_allow_html=True)

    if st.button("🔮 Predict Demand"):
        row = pd.DataFrame([{f: input_vals.get(f, 0.0) for f in feature_cols}])
        pred_val = float(model.predict(row)[0])
        conf = min(99, int(metrics["r2"] * 100))

        st.markdown(f"""
        <div class="pred-result">
            <div style='font-size:0.78rem;color:#64748b;margin-bottom:0.4rem'>PREDICTED {target.upper()}</div>
            <div class="pred-number">{pred_val:.1f}</div>
            <div style='font-size:0.82rem;color:#64748b;margin-top:0.4rem'>units</div>
            <div style='margin-top:1rem;font-size:0.78rem;color:#64748b'>
                Confidence: <b style='color:#14b8a6'>{conf}%</b> &nbsp;|&nbsp;
                R²: <b style='color:#6366f1'>{metrics['r2']:.4f}</b> &nbsp;|&nbsp;
                RMSE: <b style='color:#f59e0b'>{metrics['rmse']:.2f}</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        avg = float(df_raw[target].mean())
        if pred_val > avg * 1.5:
            rec, cls = "🚀 <b>High Demand.</b> Increase inventory and ensure supply chain readiness.", "teal"
        elif pred_val > avg:
            rec, cls = "✅ <b>Moderate-High Demand.</b> Maintain stock with slight safety buffer.", ""
        else:
            rec, cls = "⚠️ <b>Below Average Demand.</b> Consider promotions or reduced procurement.", "amber"
        st.markdown(insight(f"📋 Recommendation: {rec}", cls), unsafe_allow_html=True)

        result_df = pd.DataFrame([input_vals])
        result_df["predicted_" + target] = pred_val
        st.download_button("⬇️ Download Prediction", to_csv(result_df), "prediction.csv", "text/csv")

# ═══════════════════════════════════════════════════════
# ADVANCED ANALYTICS
# ═══════════════════════════════════════════════════════
elif nav == "📈 Advanced Analytics":
    st.markdown(section("📈", "Advanced Analytics", "TRENDS & PATTERNS", "badge-teal"), unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📅 Temporal Trends", "🏪 Category Deep-Dive", "🔍 Outlier Detection"])

    with tab1:
        dc = meta.get("date_col")
        if dc and dc + "_parsed" in df_raw.columns:
            ts_df = df_raw.copy()
            ts_df["__date"] = ts_df[dc + "_parsed"]
            col1, col2 = st.columns(2)

            with col1:
                monthly = (ts_df.groupby(ts_df["__date"].dt.to_period("M"))[target]
                           .agg(["sum","mean"]).reset_index())
                monthly["__date"] = monthly["__date"].astype(str)
                fig = go.Figure()
                fig.add_trace(go.Bar(x=monthly["__date"], y=monthly["sum"],
                    name="Total", marker_color="#6366f1", opacity=0.7))
                fig.add_trace(go.Scatter(x=monthly["__date"], y=monthly["mean"],
                    name="Avg", mode="lines+markers", yaxis="y2",
                    line=dict(color="#14b8a6", width=2)))
                fig.update_layout(**PLOTLY_LAYOUT, height=360,
                    yaxis2=dict(overlaying="y", side="right", gridcolor="rgba(0,0,0,0)"),
                    title=dict(text="Monthly Sales Trend", font=dict(color="#1e293b")))
                st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)

            with col2:
                if "_year" in ts_df.columns and "_month" in ts_df.columns:
                    yoy = ts_df.groupby(["_year","_month"])[target].sum().reset_index()
                    yoy["_year"] = yoy["_year"].astype(str)
                    fig2 = go.Figure()
                    for i, yr in enumerate(yoy["_year"].unique()):
                        sub = yoy[yoy["_year"] == yr]
                        fig2.add_trace(go.Scatter(
                            x=sub["_month"], y=sub[target], name=yr,
                            mode="lines+markers",
                            line=dict(color=COLOR_SEQ[i % len(COLOR_SEQ)], width=2)))
                    apply_theme(fig2, "Year-over-Year Monthly Pattern")
                    fig2.update_layout(height=360, xaxis_title="Month", yaxis_title=target)
                    st.plotly_chart(fig2, use_container_width=True, config=PLOTLY_CONFIG)
        else:
            # No date col — show rolling mean + cumulative sum as useful alternatives
            st.info("ℹ️ No date column detected in this dataset. Showing statistical trends instead.")
            num_series = df_raw[target].dropna().reset_index(drop=True)
            roll = num_series.rolling(window=max(10, len(num_series)//50), min_periods=1).mean()
            cumsum = num_series.cumsum()

            col1, col2 = st.columns(2)
            with col1:
                fig = go.Figure()
                fig.add_trace(go.Scatter(y=num_series.values, mode="lines", name="Raw",
                    line=dict(color="#c7d2fe", width=1), opacity=0.5))
                fig.add_trace(go.Scatter(y=roll.values, mode="lines", name="Rolling Avg",
                    line=dict(color="#6366f1", width=2.5)))
                apply_theme(fig, f"{target} — Rolling Average Trend")
                fig.update_layout(height=360, xaxis_title="Row Index", yaxis_title=target)
                st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)
            with col2:
                fig2 = go.Figure(go.Scatter(
                    y=cumsum.values, mode="lines", name="Cumulative",
                    line=dict(color="#14b8a6", width=2.5),
                    fill="tozeroy", fillcolor="rgba(20,184,166,0.08)"))
                apply_theme(fig2, f"{target} — Cumulative Sum")
                fig2.update_layout(height=360, xaxis_title="Row Index", yaxis_title=f"Cumulative {target}")
                st.plotly_chart(fig2, use_container_width=True, config=PLOTLY_CONFIG)

    with tab2:
        for cat in meta["cat_cols"][:3]:
            if cat in df_raw.columns and target in df_raw.columns:
                agg_df = (df_raw.groupby(cat)[target]
                          .agg(mean="mean", sum="sum", count="count")
                          .reset_index()
                          .sort_values("sum", ascending=False)
                          .head(20))
                fig = make_subplots(rows=1, cols=2,
                    subplot_titles=[f"Total {target} by {cat}", f"Avg {target} by {cat}"])
                fig.add_trace(go.Bar(x=agg_df[cat].astype(str), y=agg_df["sum"],
                    marker_color=[COLOR_SEQ[i % len(COLOR_SEQ)] for i in range(len(agg_df))], name="Total"), row=1, col=1)
                fig.add_trace(go.Bar(x=agg_df[cat].astype(str), y=agg_df["mean"],
                    marker_color=[COLOR_SEQ[i % len(COLOR_SEQ)] for i in range(len(agg_df))], name="Avg"), row=1, col=2)
                fig.update_layout(**PLOTLY_LAYOUT, height=340,
                    title=dict(text=cat, font=dict(color="#1e293b")), showlegend=False)
                st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)

    with tab3:
        num_cols_plot = [c for c in df_raw.select_dtypes(include=[np.number]).columns
                         if c not in meta["id_cols"]]
        if num_cols_plot:
            chosen_col = st.selectbox("Column for outlier analysis", num_cols_plot)
            q1, q3 = df_raw[chosen_col].quantile(0.25), df_raw[chosen_col].quantile(0.75)
            iqr = q3 - q1
            lo_b, hi_b = q1 - 1.5*iqr, q3 + 1.5*iqr
            outliers = df_raw[(df_raw[chosen_col] < lo_b) | (df_raw[chosen_col] > hi_b)]

            c1, c2 = st.columns(2)
            with c1:
                fig = go.Figure(go.Box(
                    y=df_raw[chosen_col], name=chosen_col,
                    marker_color="#6366f1", boxmean="sd",
                    boxpoints="outliers", jitter=0.3, pointpos=-1.8))
                apply_theme(fig, f"Box Plot — {chosen_col}")
                fig.update_layout(height=380)
                st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)
            with c2:
                st.markdown(insight(f"<b>IQR:</b> {iqr:.2f}"), unsafe_allow_html=True)
                st.markdown(insight(f"<b>Lower bound:</b> {lo_b:.2f}", "teal"), unsafe_allow_html=True)
                st.markdown(insight(f"<b>Upper bound:</b> {hi_b:.2f}", "teal"), unsafe_allow_html=True)
                st.markdown(insight(
                    f"<b>Outliers:</b> {len(outliers):,} rows ({len(outliers)/len(df_raw)*100:.1f}%)", "amber"),
                    unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════
# BUSINESS INSIGHTS
# ═══════════════════════════════════════════════════════
elif nav == "💡 Business Insights":
    st.markdown(section("💡", "Business Insights", "AI GENERATED", "badge-teal"), unsafe_allow_html=True)

    if target in df_raw.columns:
        ts = df_raw[target]
        avg_d, q25, q75, q99 = ts.mean(), ts.quantile(0.25), ts.quantile(0.75), ts.quantile(0.99)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**📦 Demand Distribution**")
            fig = go.Figure(go.Histogram(x=ts, nbinsx=60, marker_color="#6366f1", opacity=0.85))
            for val, label, color in [(q25,"Q25","#f59e0b"),(avg_d,"Mean","#14b8a6"),(q75,"Q75","#ec4899")]:
                fig.add_vline(x=val, line=dict(color=color, dash="dash", width=1.5),
                              annotation_text=label, annotation_font=dict(color=color, size=11))
            apply_theme(fig, f"{target} Distribution")
            fig.update_layout(height=320)
            st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)

        with col2:
            st.markdown("**📊 Demand Segments**")
            mx = ts.max()
            bins_series = pd.cut(ts,
                bins=[0, q25, avg_d, q75, q99, mx + 1e-9],
                labels=["Very Low","Low","Medium","High","Peak"],
                include_lowest=True)
            seg = bins_series.value_counts().sort_index()
            fig2 = go.Figure(go.Pie(
                labels=seg.index.tolist(), values=seg.values,
                hole=0.5, marker=dict(colors=COLOR_SEQ[:5])))
            fig2.update_layout(**PLOTLY_LAYOUT, height=320,
                title=dict(text="Demand Segments", font=dict(color="#1e293b")))
            st.plotly_chart(fig2, use_container_width=True, config=PLOTLY_CONFIG)

    for cat in meta["cat_cols"][:2]:
        if cat in df_raw.columns and target in df_raw.columns:
            st.markdown(f"<br>**🏷 {cat.replace('_',' ').title()} Performance**", unsafe_allow_html=True)
            agg = df_raw.groupby(cat)[target].mean().sort_values(ascending=False)
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("🟢 **Top Performers**")
                for k, v in agg.head(3).items():
                    st.markdown(insight(f"<b>{cat} {k}</b>: avg {v:.1f} — prioritise stock & promos.", "teal"), unsafe_allow_html=True)
            with c2:
                st.markdown("🔴 **Low Performers**")
                for k, v in agg.tail(3).items():
                    st.markdown(insight(f"<b>{cat} {k}</b>: avg {v:.1f} — review pricing or discontinue.", "amber"), unsafe_allow_html=True)

    st.markdown("<br>**🤖 AI Insights**", unsafe_allow_html=True)
    r2p = metrics["r2"] * 100
    st.markdown(insight(
        f"📌 Model explains <b>{r2p:.1f}%</b> of demand variance — "
        f"{'excellent' if r2p > 85 else 'good' if r2p > 70 else 'moderate'} predictive power."), unsafe_allow_html=True)
    st.markdown(insight(
        f"📌 Average error (RMSE): <b>{metrics['rmse']:.2f}</b> units "
        f"({metrics['rmse']/df_raw[target].mean()*100:.1f}% of avg demand).", "teal"), unsafe_allow_html=True)
    if imp_df is not None and len(imp_df):
        st.markdown(insight(
            f"📌 <b>{imp_df.iloc[0]['Feature']}</b> is the strongest demand driver. "
            "Ensuring accurate data for this feature maximises forecast quality.", "amber"), unsafe_allow_html=True)

    health = min(100, int(metrics["r2"] * 60 + max(0, 1 - metrics["mape"] / 100) * 40))
    st.markdown("<br>**🩺 Forecast Readiness Score**", unsafe_allow_html=True)
    fig_g = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=health,
        title=dict(text="Forecast Readiness", font=dict(color="#64748b")),
        delta=dict(reference=70),
        number=dict(suffix="/100", font=dict(color="#1e293b", size=26)),
        gauge=dict(
            axis=dict(range=[0, 100]),
            bar=dict(color="#6366f1"),
            steps=[
                dict(range=[0,  40], color="rgba(239,68,68,0.16)"),
                dict(range=[40, 70], color="rgba(245,158,11,0.16)"),
                dict(range=[70,100], color="rgba(20,184,166,0.16)"),
            ],
            threshold=dict(line=dict(color="#14b8a6", width=3), thickness=0.75, value=80)
        )
    ))
    fig_g.update_layout(**PLOTLY_LAYOUT, height=290)
    st.plotly_chart(fig_g, use_container_width=True, config=PLOTLY_CONFIG)

# ═══════════════════════════════════════════════════════
# EXPORT
# ═══════════════════════════════════════════════════════
elif nav == "⬇️ Export":
    st.markdown(section("⬇️", "Export & Download", "DATA PRODUCTS", "badge-amber"), unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown("**📄 Test Set Predictions**")
        st.markdown("Actual vs predicted values for the held-out test set.")
        pred_export = pd.DataFrame({
            "actual_" + target:    y_test,
            "predicted_" + target: y_pred,
            "residual":            y_test - y_pred
        })
        st.download_button("⬇️ Download Predictions CSV", to_csv(pred_export),
                           "predictions.csv", "text/csv")
        st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown("**📊 Feature Importance**")
        st.markdown("Top 20 features ranked by importance score.")
        st.download_button("⬇️ Download Feature CSV", to_csv(imp_df),
                           "feature_importance.csv", "text/csv")
        st.markdown('</div>', unsafe_allow_html=True)

    with c3:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown("**📋 Model Summary**")
        st.markdown("Key metrics and model metadata.")
        summary = pd.DataFrame([{
            "Model":      "RandomForestRegressor",
            "Target":     target,
            "R2":         round(metrics["r2"],   4),
            "MAE":        round(metrics["mae"],  4),
            "RMSE":       round(metrics["rmse"], 4),
            "MSE":        round(metrics["mse"],  4),
            "MAPE_%":     round(metrics["mape"], 4),
            "Train_rows": int(len(df_raw) * 0.8),
            "Test_rows":  len(y_test),
            "Features":   len(feature_cols),
            "Generated":  datetime.now().isoformat()
        }])
        st.download_button("⬇️ Download Summary CSV", to_csv(summary),
                           "model_summary.csv", "text/csv")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
    st.markdown(f"**📦 Full Dataset** — {df_raw.shape[0]:,} rows × {df_raw.shape[1]} cols")
    st.download_button("⬇️ Download Full Dataset CSV", to_csv(df_raw),
                       "dataset_full.csv", "text/csv")
    st.markdown('</div>', unsafe_allow_html=True)

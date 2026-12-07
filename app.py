"""AI Growth Assistant — Streamlit app.

Run:  streamlit run app.py
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from dotenv import load_dotenv
from sklearn.decomposition import PCA

from src import cleaning, keywords, pipeline, sentiment
from src.evaluate import run_eval
from src.llm import GROQ_MODEL, LLM
from src.preprocess import clean_text, extract_emojis, extract_hashtags, hf_tokenize, simple_tokenize
from src.rag import pct
from src.recommend import data_brief, evaluate_ideas, generate_ideas

load_dotenv()


def _server_key() -> str:
    """Groq key from .env / environment, or from Streamlit Cloud secrets."""
    key = os.getenv("GROQ_API_KEY", "")
    if not key:
        try:
            key = st.secrets.get("GROQ_API_KEY", "")
        except Exception:  # no secrets.toml
            key = ""
    return key


SERVER_KEY = _server_key()
st.set_page_config(page_title="AI Growth Assistant", page_icon="🚀", layout="wide")

ROOT = Path(__file__).parent
DATASETS = {
    "Kaggle · Instagram Reach (real, data-science creator)": ROOT / "data" / "raw" / "instagram_reach_kaggle.csv",
    "Messy export (cleaning-pipeline test)": ROOT / "data" / "raw" / "messy_example.csv",
    "Demo · Mumbai lifestyle creator (synthetic)": ROOT / "data" / "posts.csv",
}
DEMO_NAME = "Demo · Mumbai lifestyle creator (synthetic)"
if not DATASETS[DEMO_NAME].exists():
    from data.generate_data import main as gen
    gen(out=str(DATASETS[DEMO_NAME]))
if not DATASETS["Messy export (cleaning-pipeline test)"].exists():
    import runpy
    runpy.run_path(str(ROOT / "data" / "make_messy_example.py"))

# ------------------------------------------------------------------ look & feel (neobrutalism)
# Flat brights, thick black outlines, hard offset shadows. Chart series use a validated light-mode
# categorical order; status colours are reserved for Rising / Stable / Declining.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, INK, INK2, GRID = "#257de0", "#000000", "#333333", "#e6e0d4"
BLUES = ["#b6d5f8", "#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]
STATUS = {"Rising": ("#0aac23", "▲"), "Stable": ("#e7e7e7", "■"), "Declining": ("#dc3c3d", "▼")}
CARD_COLORS = ["#ffd23f", "#ff90e8", "#7df9ff", "#b8ff9f", "#ffb86b"]

pio.templates["growth"] = go.layout.Template(layout=dict(
    paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", colorway=SERIES,
    font=dict(family="Space Grotesk, Arial, sans-serif", color=INK, size=13),
    title=dict(font=dict(size=16, color=INK, weight=700), x=0.01, xanchor="left", y=0.96),
    xaxis=dict(gridcolor=GRID, showline=True, linecolor=INK, linewidth=2, zeroline=False, ticks="outside",
               tickcolor=INK, tickfont=dict(color=INK2), title=dict(font=dict(color=INK2))),
    yaxis=dict(gridcolor=GRID, showline=True, linecolor=INK, linewidth=2, zeroline=False, ticks="outside",
               tickcolor=INK, tickfont=dict(color=INK2), title=dict(font=dict(color=INK2))),
    legend=dict(font=dict(color=INK), orientation="h", yanchor="top", y=-0.2, x=0, title=dict(text="")),
    hoverlabel=dict(bgcolor="#ffffff", bordercolor=INK, font=dict(color=INK, family="Space Grotesk")),
    margin=dict(l=12, r=16, t=52, b=12), bargap=0.3,
))
pio.templates.default = "plotly_white+growth"

NB = "border:3px solid #000; box-shadow:5px 5px 0 #000;"
st.markdown(f"""
<style>
.block-container {{padding-top: 2rem; max-width: 1400px;}}
h1, h2, h3, h4 {{font-weight: 700 !important; letter-spacing: -0.02em;}}

/* hero + tags */
.hero {{background:#ffd23f; {NB} border-radius:6px; padding:1.4rem 1.6rem; margin-bottom:1.2rem;}}
.hero h1 {{font-size:2.3rem; margin:0 0 .2rem 0; padding:0; color:#000;}}
.hero p {{color:#000; margin:0; font-size:1rem; font-weight:500;}}
.hero .tag {{display:inline-block; margin:.8rem .5rem 0 0; padding:.2rem .7rem; background:#fff; color:#000;
             border:2px solid #000; box-shadow:3px 3px 0 #000; border-radius:4px; font-size:.82rem; font-weight:600;}}

/* cards: metrics, bordered containers, expanders, charts, tables, chat, code */
[data-testid="stMetric"] {{{NB} border-radius:6px !important; padding:.9rem 1rem !important; background:#fff;}}
[data-testid="stColumn"]:nth-child(1) [data-testid="stMetric"] {{background:{CARD_COLORS[0]};}}
[data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] {{background:{CARD_COLORS[1]};}}
[data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"] {{background:{CARD_COLORS[2]};}}
[data-testid="stColumn"]:nth-child(4) [data-testid="stMetric"] {{background:{CARD_COLORS[3]};}}
[data-testid="stColumn"]:nth-child(5) [data-testid="stMetric"] {{background:{CARD_COLORS[4]};}}
[data-testid="stMetricValue"] {{font-size:2rem; font-weight:700;}}
[data-testid="stMetricLabel"] p {{font-weight:700; font-size:.88rem;}}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {{overflow:visible !important; text-overflow:clip !important;
    white-space:normal !important;}}
[class*="st-key-card"] {{{NB} border-radius:6px !important; background:#fff; padding:1rem 1.1rem !important;}}
/* equal-height cards in a row: stretch the columns, then let the card fill its column */
[data-testid="stHorizontalBlock"]:has([class*="st-key-card"]) {{align-items:stretch !important;}}
[data-testid="stColumn"]:has([class*="st-key-card"]) > [data-testid="stVerticalBlock"] {{height:100%;}}
[data-testid="stLayoutWrapper"]:only-child:has(> [class*="st-key-card"]) {{height:100%;}}
[data-testid="stLayoutWrapper"]:only-child > [class*="st-key-card"] {{height:100%;}}
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {{align-items:stretch !important;}}
[data-testid="stColumn"]:has([data-testid="stMetric"]) > [data-testid="stVerticalBlock"],
[data-testid="stColumn"]:has([data-testid="stMetric"]) [data-testid="stElementContainer"]:has([data-testid="stMetric"]),
[data-testid="stColumn"] [data-testid="stMetric"] {{height:100%;}}
[data-testid="stExpander"] details {{{NB} border-radius:6px; background:#fff;}}
[data-testid="stExpander"] summary {{font-weight:600;}}
[data-testid="stPlotlyChart"] {{{NB} border-radius:6px; background:#fff; padding:6px;}}
[data-testid="stDataFrame"] {{{NB} border-radius:6px;}}
[data-testid="stChatMessage"] {{{NB} border-radius:6px; background:#fff; margin-bottom:.8rem;}}
[data-testid="stCode"] pre, .stCode pre {{border:3px solid #000 !important; border-radius:6px; background:#fff !important;}}
[data-testid="stAlert"] {{border:3px solid #000; border-radius:6px; box-shadow:4px 4px 0 #000;}}

/* buttons */
.stButton button, .stDownloadButton button {{border:3px solid #000 !important; box-shadow:4px 4px 0 #000;
    border-radius:6px; background:#fff; color:#000; font-weight:600; transition:transform .06s, box-shadow .06s;}}
.stButton button:hover, .stDownloadButton button:hover {{transform:translate(2px,2px); box-shadow:2px 2px 0 #000;
    background:#7df9ff; color:#000; border-color:#000 !important;}}
.stButton button:active {{transform:translate(4px,4px); box-shadow:none;}}
.stButton button[kind="primary"] {{background:#ff90e8;}}

/* tabs */
[data-testid="stTabs"] [role="tablist"] {{gap:.55rem; flex-wrap:wrap; border-bottom:none; box-shadow:none; padding-bottom:6px;}}
[data-testid="stTabs"] [role="tablist"] > :not([role="tab"]) {{display:none;}}
[data-testid="stTab"] {{border:3px solid #000; border-radius:6px; padding:.3rem .7rem; background:#fff;
    box-shadow:3px 3px 0 #000; transition:transform .06s, box-shadow .06s;}}
[data-testid="stTab"] p {{font-weight:600; color:#000 !important; font-size:.9rem;}}
[data-testid="stTabs"] [role="tablist"] + div, [data-testid="stTabs"] hr {{border:none !important;}}
[data-testid="stTab"]:hover {{background:#7df9ff;}}
[data-testid="stTab"][aria-selected="true"] {{background:#ffd23f; transform:translate(2px,2px); box-shadow:1px 1px 0 #000;}}

/* inputs */
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"], [data-testid="stChatInput"] > div
    {{border:3px solid #000 !important; border-radius:6px !important; box-shadow:3px 3px 0 #000; background:#fff;}}
[data-testid="stFileUploaderDropzone"] {{border:3px dashed #000; border-radius:6px; background:#fff;}}

/* sidebar */
[data-testid="stSidebar"] {{border-right:3px solid #000;}}

/* chips, pills, insight cards */
.chip {{display:inline-block; margin:3px 6px 3px 0; padding:2px 10px; border:2px solid #000; border-radius:4px;
        background:#fff; box-shadow:2px 2px 0 #000; color:#000; font-size:.85rem; font-family:'Space Mono', monospace;}}
.chip.sub {{background:#c9f0ff;}}
.pill {{display:inline-block; padding:1px 10px; border:2px solid #000; border-radius:4px; font-size:.78rem;
        font-weight:700; color:#000; box-shadow:2px 2px 0 #000;}}
.insight {{font-size:.75rem; font-weight:700; text-transform:uppercase; letter-spacing:.07em; color:#000;
           background:#000; color:#fff; display:inline-block; padding:1px 8px; margin-bottom:.45rem;}}
.insight-v {{font-size:1.3rem; font-weight:700; color:#000; line-height:1.25;}}
.insight-s {{font-size:.88rem; color:#333; margin-top:.35rem;}}
.step {{display:inline-block; background:#000; color:#fff; font-size:.78rem; font-weight:700; text-transform:uppercase;
        letter-spacing:.05em; padding:2px 8px; margin:.8rem 0 .4rem 0;}}
</style>
""", unsafe_allow_html=True)


def chart(fig, pct_y=False, pct_x=False, height=360):
    if pct_y:
        fig.update_yaxes(tickformat=".1%")
    if pct_x:
        fig.update_xaxes(tickformat=".1%")
    fig.update_layout(height=height)
    # neobrutal marks: black outlines on bars and dots, chunky lines
    fig.update_traces(marker_line=dict(width=2, color="#000"), selector=dict(type="bar"))
    for t in fig.data:
        if t.type == "scatter":
            if t.mode and "lines" in t.mode:
                t.line.width = 3
            t.marker.line = dict(width=1.5, color="#000")
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def status_pill(status: str) -> str:
    label = status.split(" ", 1)[-1]
    color, icon = STATUS.get(label, ("#e7e7e7", "■"))
    return f'<span class="pill" style="background:{color}">{icon} {label}</span>'


def chips(items, cls="chip") -> str:
    return " ".join(f'<span class="{cls}">{html.escape(str(t))}</span>' for t in items) or "<i>none</i>"


def card(where=st, **kw):
    """A neobrutal card: bordered container with a key so CSS can style it."""
    card.n = getattr(card, "n", 0) + 1
    return where.container(border=True, key=f"card_{card.n}", **kw)


def insight(col, label, value, sub=""):
    with card(col):
        st.markdown(f'<div class="insight">{label}</div><div class="insight-v">{html.escape(value)}</div>'
                    f'<div class="insight-s">{sub}</div>', unsafe_allow_html=True)


# Bump when src/ changes what a Bundle holds: it is part of the cache key, so a redeploy never serves
# objects built by older code (Streamlit Cloud can reload the code without clearing st.cache_resource).
PIPELINE_VERSION = "2"


@st.cache_resource(show_spinner="Cleaning data, then running the NLP pipeline (embeddings, topics, trends, sentiment)…")
def load_bundle(csv_bytes: bytes, k: int | None, mapping_json: str, version: str = ""):
    return pipeline.build_from_bytes(csv_bytes, k=k, mapping=json.loads(mapping_json) or None)


@st.cache_resource(show_spinner="Indexing the knowledge base into the vector store…")
def load_assistant(csv_bytes: bytes, k: int | None, mapping_json: str, api_key: str, model: str, version: str = ""):
    b = load_bundle(csv_bytes, k, mapping_json, PIPELINE_VERSION)
    llm = LLM(api_key=api_key or None, model=model)
    return pipeline.make_assistant(b, llm=llm), llm


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## 🚀 AI Growth Assistant")
    st.caption("NLP + RAG analytics copilot for Instagram creators")
    choice = st.radio("Dataset", list(DATASETS) + ["Upload my own CSV"], index=0)
    mapping: dict = {}
    if choice == "Upload my own CSV":
        up = st.file_uploader("CSV export (any column names)", type="csv",
                              help="Needs at least a caption/text column and a likes column. Everything else is "
                                   "mapped, cleaned or derived automatically.")
        if up is None:
            st.info("Upload a CSV to continue. Showing the Kaggle dataset meanwhile.")
            csv_bytes = DATASETS[list(DATASETS)[0]].read_bytes()
        else:
            csv_bytes = up.getvalue()
            raw_cols = list(cleaning.read_csv_bytes(csv_bytes)[0].columns)
            guess = cleaning.guess_mapping(raw_cols)
            with st.expander("Column mapping", expanded=not all(guess[c] for c in cleaning.REQUIRED)):
                st.caption("Auto-detected. Fix anything that's wrong.")
                for target in cleaning.TARGETS:
                    opts = ["—"] + raw_cols
                    cur = guess[target]
                    sel = st.selectbox(target, opts, index=opts.index(cur) if cur in opts else 0, key=f"map_{target}")
                    if sel != (cur or "—"):
                        mapping[target] = None if sel == "—" else sel
    else:
        csv_bytes = DATASETS[choice].read_bytes()
    k_choice = st.select_slider("Topic clusters (k)", options=["auto", 3, 4, 5, 6, 7, 8], value="auto",
                                help="How many content topics to split posts into. 'auto' picks by silhouette score.")
    k = None if k_choice == "auto" else int(k_choice)
    with st.expander("⚙️ LLM settings"):
        # The server key is never sent to the browser: the box starts empty and only overrides it.
        user_key = st.text_input("Groq API key", value="", type="password",
                                 placeholder="Using the server key" if SERVER_KEY else "gsk_…",
                                 help="Free at console.groq.com. Without a key the app runs in retrieval-only mode.")
        model = st.text_input("Groq model", value=GROQ_MODEL)
    api_key = user_key.strip() or SERVER_KEY

mapping_json = json.dumps(mapping, sort_keys=True)
try:
    b = load_bundle(csv_bytes, k, mapping_json, PIPELINE_VERSION)
except ValueError as e:
    st.error(f"Couldn't use this file: {e}")
    st.stop()
assistant, llm = load_assistant(csv_bytes, k, mapping_json, api_key, model, PIPELINE_VERSION)
df = b.df
cl = b.cleaning
has_hours = len(b.times["by_hour"]) > 0
multi_format = df["format"].nunique() > 1
followers_derived = cl.has("Derive column") and any("running total" in e["detail"] for e in cl.log)

with st.sidebar:
    st.divider()
    st.markdown("**System status**")
    ok = "🟢"
    st.markdown(
        f"{ok} Cleaning: {cl.rows_in} → {cl.rows_out} rows  \n"
        f"{ok} Embeddings: `{b.embedder.mode}`  \n"
        f"{ok} Vector store: `{assistant.store.backend}` · {len(assistant.store)} docs  \n"
        f"{ok if not b.sentiment.empty else '⚪'} Sentiment: "
        f"`{sentiment.model_name() if not b.sentiment.empty else 'no comment text'}`  \n"
        f"{ok if llm.available else '🟠'} LLM: `{llm.model if llm.available else 'offline (no key)'}`")

# ------------------------------------------------------------------ header
span = f"{df['timestamp'].min():%d %b %Y} – {df['timestamp'].max():%d %b %Y}"
src_name = choice if choice != "Upload my own CSV" else "Your upload"
st.markdown(f"""
<div class="hero">
  <h1>AI Growth Assistant</h1>
  <p>Cleans your post export, finds what content is rising or fading, and answers growth questions grounded in your own numbers.</p>
  <span class="tag">📁 {html.escape(src_name)}</span><span class="tag">🗓️ {span}</span>
  <span class="tag">🧹 {cl.rows_in} raw rows → {cl.rows_out} clean posts</span>
  <span class="tag">🧠 {b.cluster_info['k']} topics</span>
</div>""", unsafe_allow_html=True)

tabs = st.tabs(["📊 Overview", "🧹 Data cleaning", "🔤 NLP pipeline", "#️⃣ Hashtags", "📈 Trends",
                "🤖 Growth assistant", "💡 Ideas", "🧪 Evaluation"])

# ------------------------------------------------------------------ overview
with tabs[0]:
    c = st.columns(5)
    c[0].metric("Posts", f"{len(df):,}", border=True)
    c[1].metric("Engagement", pct(df["engagement_rate"].mean()), border=True,
                help="(likes + comments + saves + shares) ÷ reach")
    c[2].metric("Avg reach", f"{int(df['reach'].mean()):,}", border=True)
    f0, f1 = int(df["followers"].iloc[0]), int(df["followers"].iloc[-1])
    if followers_derived:
        c[3].metric("New followers", f"{f1:,}", border=True, help="Running total of new follows in this period")
    else:
        c[3].metric("Followers", f"{f1:,}", f"{f1 - f0:+,}" if f0 else None, border=True)
    c[4].metric("Total saves", f"{int(df['saves'].sum()):,}", border=True)

    # key insights
    tr = b.trends
    rising = tr[tr["status"].str.contains("Rising")]
    top_topic = (rising.iloc[0] if not rising.empty else tr.sort_values("avg_engagement_rate", ascending=False).iloc[0])
    best_day = b.times["by_day"]
    i = st.columns(4)
    insight(i[0], "Rising topic" if not rising.empty else "Strongest topic", top_topic["topic"],
            f"{status_pill(top_topic['status'])} &nbsp;{top_topic['recent_vs_earlier']} lately")
    if multi_format:
        bf = b.times["by_format"]
        insight(i[1], "Best format", bf.index[0], f"{pct(bf.iloc[0]['mean'])} avg engagement · {int(bf.iloc[0]['count'])} posts")
    else:
        insight(i[1], "Best weekday", best_day.index[0], f"{pct(best_day.iloc[0])} vs {pct(best_day.iloc[-1])} ({best_day.index[-1][:3]})")
    if has_hours:
        bh = b.times["by_hour"]
        insight(i[2], "Best time to post", f"{bh.index[0]:02d}:00", f"{pct(bh.iloc[0]['mean'])} avg engagement")
    else:
        worst = tr.sort_values("recent_vs_earlier", key=lambda s: s.str.rstrip("%").astype(float)).iloc[0]
        insight(i[2], "Fading fastest", worst["topic"], f"{status_pill(worst['status'])} &nbsp;{worst['recent_vs_earlier']}")
    if not b.hashtags.empty:
        h = b.hashtags.iloc[0]
        insight(i[3], "Top hashtag", h["hashtag"], f"{h['lift_vs_account']}× avg engagement · {h['uses']} uses")

    weekly = df.groupby("week").agg(engagement_rate=("engagement_rate", "mean"), posts=("post_id", "count")).reset_index()
    fig = px.line(weekly, x="week", y="engagement_rate", markers=True, title="Weekly engagement rate",
                  labels={"week": "", "engagement_rate": "Engagement rate"}, hover_data={"posts": True})
    fig.update_traces(line=dict(color=BLUE), marker=dict(size=9))
    fig.add_hline(y=df["engagement_rate"].mean(), line_dash="dot", line_color=INK2,
                  annotation_text="average", annotation_font_color=INK2)
    chart(fig, pct_y=True)

    l, r = st.columns(2)
    with l:
        if multi_format:
            fmt = b.times["by_format"].reset_index()
            fig = px.bar(fmt, x="format", y="mean", text_auto=".1%", title="Engagement rate by format",
                         labels={"mean": "Engagement rate", "format": ""}, hover_data={"count": True})
        else:
            days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            bd = df.groupby("weekday")["engagement_rate"].agg(["mean", "count"]).reindex(days).dropna().reset_index()
            fig = px.bar(bd, x="weekday", y="mean", text_auto=".1%", title="Engagement rate by weekday",
                         labels={"mean": "Engagement rate", "weekday": ""}, hover_data={"count": True})
        fig.update_traces(marker_color=BLUE, textfont_color=INK, textposition="outside", cliponaxis=False)
        chart(fig, pct_y=True)
    with r:
        if has_hours:
            hr = b.times["by_hour"].reset_index().sort_values("hour")
            fig = px.bar(hr, x="hour", y="mean", title="Engagement rate by posting hour",
                         labels={"mean": "Engagement rate", "hour": "Hour of day"}, hover_data={"count": True})
            fig.update_traces(marker_color=BLUE)
            fig.update_xaxes(dtick=2)
        else:
            fig = px.scatter(df, x="reach", y="engagement_rate", title="Reach vs engagement rate (each dot is a post)",
                             labels={"reach": "Reach", "engagement_rate": "Engagement rate"}, log_x=True,
                             hover_data=["post_id", "topic"])
            fig.update_traces(marker=dict(size=8, color=BLUE, opacity=.75, line=dict(width=1.5, color="#000")))
        chart(fig, pct_y=True)

    st.markdown("##### Top posts")
    top = df.sort_values("engagement_rate", ascending=False).copy()
    top["caption"] = top["caption"].str.split("\n").str[0].str.slice(0, 110)
    st.dataframe(top[["post_id", "timestamp", "format", "topic", "caption", "likes", "saves", "reach", "engagement_rate"]],
                 width="stretch", height=300, hide_index=True,
                 column_config={"engagement_rate": st.column_config.ProgressColumn(
                     "Engagement", format="percent", min_value=0, max_value=float(df["engagement_rate"].max())),
                     "timestamp": st.column_config.DatetimeColumn("Posted", format="D MMM YYYY"),
                     "caption": st.column_config.TextColumn("Caption", width="large"),
                     "reach": st.column_config.NumberColumn("Reach", format="localized")})

# ------------------------------------------------------------------ data cleaning
with tabs[1]:
    st.subheader("🧹 Data cleaning: stage 0 of the pipeline")
    st.caption("Every dataset, including uploads, is cleaned before any analysis. Nothing is silently changed: "
               "each fix is listed here.")
    c = st.columns(4)
    c[0].metric("Raw rows", cl.rows_in, border=True)
    c[1].metric("Clean posts", cl.rows_out, f"{cl.rows_out - cl.rows_in:+}" if cl.rows_out != cl.rows_in else None,
                border=True)
    c[2].metric("Fixes applied", sum(1 for e in cl.log if e["step"] not in ("Done", "Note")), border=True)
    c[3].metric("Flagged outliers", int(df["is_outlier"].sum()) if "is_outlier" in df else 0, border=True,
                help="Kept in the data, but marked so you can sanity-check them")
    log = pd.DataFrame([e for e in cl.log if e["step"] != "Done"])
    if not log.empty:
        log["rows"] = log["rows"].map(lambda v: "" if v is None or pd.isna(v) else f"{int(v):,}")
    if log.empty:
        st.success("This file was already clean. Nothing needed fixing.")
    else:
        st.dataframe(log.rename(columns={"step": "Step", "detail": "What was done", "rows": "Rows affected"}),
                     width="stretch", hide_index=True, height=36 * (len(log) + 1) + 4,
                     column_config={"What was done": st.column_config.TextColumn(width="large")})
    dropped = getattr(cl, "dropped", pd.DataFrame())
    if not dropped.empty:
        with st.expander(f"Dropped rows ({len(dropped)}): exactly as they were in the file"):
            st.dataframe(dropped.rename(columns={"csv_line": "CSV line", "reason": "Why it was dropped"}),
                         width="stretch", hide_index=True)
    if "is_outlier" in df and df["is_outlier"].any():
        with st.expander(f"Flagged outliers ({int(df['is_outlier'].sum())}): kept, but worth a look"):
            st.dataframe(df.loc[df["is_outlier"], ["post_id", "timestamp", "caption", "likes", "comments", "reach",
                                                   "engagement_rate"]], width="stretch", hide_index=True)
    l, r = st.columns([1, 2])
    with l:
        st.markdown("**Column mapping**")
        st.dataframe(pd.DataFrame([{"app column": t, "from your file": s or "— (derived / default)"}
                                   for t, s in cl.mapping.items()]), hide_index=True, width="stretch")
    with r:
        raw_df, _ = cleaning.read_csv_bytes(csv_bytes)
        st.markdown("**Before → after**")
        view = st.segmented_control("View", ["Raw file", "Cleaned"], default="Cleaned", label_visibility="collapsed")
        st.dataframe(raw_df.head(200) if view == "Raw file" else cl.df.head(200), width="stretch", height=330)
    st.download_button("⬇️ Download cleaned CSV", cl.df.to_csv(index=False).encode(), "cleaned_posts.csv", "text/csv")

# ------------------------------------------------------------------ NLP pipeline
with tabs[2]:
    st.subheader("🔤 Text preprocessing pipeline")
    st.caption("Raw caption → cleaning → tokenization → entity extraction → transformer tokenization → keyphrases")
    l, r = st.columns([1, 2])
    labels = (df["post_id"] + " · " + df["caption"].str.split("\n").str[0].str.slice(0, 60)).tolist()
    pick = l.selectbox("Pick a post", labels, index=0)
    custom = r.text_input("…or paste any caption", placeholder="e.g. 5 Python tricks every data analyst should know 🔥 #python #datascience")
    raw = custom or df.set_index("post_id").loc[pick.split(" · ")[0], "caption"]
    st.markdown('<div class="step">1 · Raw text</div>', unsafe_allow_html=True)
    st.code(raw, language=None, wrap_lines=True)
    a, b2 = st.columns(2)
    with a:
        st.markdown('<div class="step">2 · Cleaned (lowercase, no URLs / mentions / emojis / punctuation)</div>',
                    unsafe_allow_html=True)
        st.code(clean_text(raw), language=None, wrap_lines=True)
        st.markdown('<div class="step">4 · Extracted entities</div>', unsafe_allow_html=True)
        st.markdown("Hashtags: " + chips(["#" + h for h in extract_hashtags(raw)]), unsafe_allow_html=True)
        st.markdown("Emojis: " + chips(extract_emojis(raw)), unsafe_allow_html=True)
    with b2:
        toks = simple_tokenize(raw)
        st.markdown(f'<div class="step">3 · Word tokens, stopwords removed ({len(toks)})</div>', unsafe_allow_html=True)
        st.markdown(chips(toks), unsafe_allow_html=True)
        hf = hf_tokenize(clean_text(raw, keep_hashtag_words=True))
        st.markdown(f'<div class="step">5 · Hugging Face subword tokens (MiniLM WordPiece, {len(hf["tokens"])})</div>',
                    unsafe_allow_html=True)
        st.markdown(chips(hf["tokens"], "chip sub"), unsafe_allow_html=True)
        if not hf["available"]:
            st.caption("transformers not installed, showing word tokens instead")
    st.markdown('<div class="step">6 · Keyphrases (KeyBERT-style: embedding similarity + MMR diversity)</div>',
                unsafe_allow_html=True)
    kp = pd.DataFrame(keywords.keybert_style(raw, b.embedder), columns=["keyphrase", "similarity"])
    st.dataframe(kp, hide_index=True, width="stretch",
                 column_config={"similarity": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})

# ------------------------------------------------------------------ hashtags & keywords
with tabs[3]:
    st.subheader("✨ Hashtag recommender for a new post")
    sample = df.sort_values("engagement_rate", ascending=False)["caption"].iloc[0].split("\n")[0][:120]
    draft = st.text_input("Draft caption", value=sample, help="Write the post you're planning; you get hashtags "
                          "from your most similar past posts, weighted by how well they performed.")
    if draft:
        sug = keywords.suggest_hashtags(draft, df, b.post_vecs, b.embedder, b.hashtags)
        if not sug.empty:
            st.markdown(chips(sug.iloc[:, 0].tolist()), unsafe_allow_html=True)
            with st.expander("Scores"):
                st.dataframe(sug, width="stretch", hide_index=True)
        st.caption("Score = similarity of your draft to past posts × the hashtag's engagement lift.")
    st.divider()
    l, r = st.columns(2)
    with l:
        kw = keywords.tfidf_keywords(df["caption"].tolist(), top_n=15)
        fig = px.bar(kw.iloc[::-1], x="score", y="keyword", orientation="h", title="Top keywords (TF-IDF)",
                     labels={"keyword": "", "score": "TF-IDF score"})
        fig.update_traces(marker_color=BLUE)
        chart(fig, height=460)
    with r:
        if not b.hashtags.empty:
            ht = b.hashtags.head(15).iloc[::-1]
            fig = px.bar(ht, x="lift_vs_account", y="hashtag", orientation="h", color="lift_vs_account",
                         color_continuous_scale=BLUES, title="Hashtag lift vs account average (1.0 = average)",
                         labels={"hashtag": "", "lift_vs_account": "Lift"}, hover_data=["uses"])
            fig.add_vline(x=1, line_dash="dot", line_color=INK2)
            fig.update_layout(coloraxis_showscale=False)
            chart(fig, height=460)
    st.markdown("##### Hashtag performance")
    st.dataframe(b.hashtags, width="stretch", height=260, hide_index=True, column_config={
        "avg_engagement_rate": st.column_config.NumberColumn("avg ER", format="percent"),
        "lift_vs_account": st.column_config.ProgressColumn("lift", format="%.2f×", min_value=0,
                                                           max_value=float(b.hashtags["lift_vs_account"].max() or 1))})
    with st.expander("Most common hashtag pairs"):
        st.dataframe(keywords.hashtag_cooccurrence(df), width="stretch", hide_index=True)

# ------------------------------------------------------------------ trends
with tabs[4]:
    st.subheader("📈 Topic discovery + trend detection")
    k_how = "chosen by silhouette" if k is None else f"set by you; auto would pick {b.cluster_info.get('auto_k', '?')}"
    st.caption(f"Captions embedded with `{b.embedder.mode}`, clustered with KMeans (k={b.cluster_info['k']}, "
               f"{k_how}), labelled with c-TF-IDF. Status compares the last 6 weeks with earlier posts.")
    per_row = min(len(tr), 4)
    for idx, t in enumerate(tr.itertuples()):
        if idx % per_row == 0:  # a fresh row of columns each time, so cards in a row share one height
            cols = st.columns(per_row)
        with card(cols[idx % per_row]):
            st.markdown(f"{status_pill(t.status)}", unsafe_allow_html=True)
            st.markdown(f"**{t.topic}**")
            st.caption(f"{t.posts} posts · {pct(t.avg_engagement_rate)} avg ER · {t.recent_vs_earlier} recently")
    with st.expander("Full trend table"):
        st.dataframe(tr, width="stretch", hide_index=True, column_config={
            c: st.column_config.NumberColumn(format="percent") for c in ("avg_engagement_rate", "recent_er", "earlier_er")})
    color_map = {t: SERIES[i % len(SERIES)] for i, t in enumerate(tr["topic"])}  # colour follows the topic
    l, r = st.columns(2)
    with l:
        coords = PCA(n_components=2, random_state=0).fit_transform(b.post_vecs)
        sc = df.assign(x=coords[:, 0], y=coords[:, 1])
        fig = px.scatter(sc, x="x", y="y", color="topic", color_discrete_map=color_map,
                         hover_data={"post_id": True, "format": True, "x": False, "y": False},
                         title="Caption embeddings (PCA), coloured by topic",
                         labels={"x": "PC 1", "y": "PC 2"})
        fig.update_traces(marker=dict(size=9, opacity=.85, line=dict(width=1.5, color="#000")))
        chart(fig, height=440)
    with r:
        tw = df.groupby(["week", "topic"])["engagement_rate"].mean().reset_index()
        tw["rolling_er"] = tw.groupby("topic")["engagement_rate"].transform(lambda s: s.rolling(3, min_periods=1).mean())
        fig = px.line(tw, x="week", y="rolling_er", color="topic", color_discrete_map=color_map,
                      title="Engagement rate by topic (3-week rolling)", labels={"week": "", "rolling_er": "Engagement rate"})
        fig.update_traces(line=dict(width=2))
        chart(fig, pct_y=True, height=440)
    if b.cluster_info["silhouette"]:
        k_now, k_auto = b.cluster_info["k"], b.cluster_info.get("auto_k", b.cluster_info["k"])
        with st.expander(f"How k was chosen (silhouette score) · k={k_now}" + ("" if k_now == k_auto else f", auto would pick {k_auto}")):
            sil = pd.DataFrame(b.cluster_info["silhouette"].items(), columns=["k", "silhouette"])
            fig = px.line(sil, x="k", y="silhouette", markers=True)
            fig.update_traces(line=dict(width=2, color=BLUE), marker=dict(size=9))
            cur = sil[sil["k"] == k_now]
            if not cur.empty:
                fig.add_scatter(x=cur["k"], y=cur["silhouette"], mode="markers+text", text=["in use"],
                                textposition="top center", showlegend=False,
                                marker=dict(size=16, color="#ff90e8", line=dict(width=2, color="#000")))
            chart(fig, height=280)
            st.caption("Higher = posts sit closer to their own topic than to the next one. "
                       "Below about 0.25 the topics overlap, so treat them as rough themes.")
    st.markdown("##### Audience sentiment (Hugging Face model on comments)")
    if b.sentiment.empty:
        st.info("This dataset has no comment text, so there's nothing to score. The demo dataset includes comments.")
    else:
        s = b.sentiment.groupby(["topic", "sentiment"]).size().reset_index(name="comments")
        fig = px.bar(s, x="comments", y="topic", color="sentiment", orientation="h", barmode="stack",
                     category_orders={"sentiment": ["negative", "neutral", "positive"]},
                     color_discrete_map={"positive": BLUE, "neutral": "#c2c2c2", "negative": "#ec4647"},
                     labels={"topic": ""})
        fig.update_traces(marker_line=dict(width=2, color="#000"))
        chart(fig, height=340)
        neg = b.sentiment[b.sentiment["sentiment"] == "negative"]
        if not neg.empty:
            with st.expander(f"Negative comments ({len(neg)})"):
                st.dataframe(neg[["post_id", "topic", "comment", "confidence"]], width="stretch", hide_index=True)

# ------------------------------------------------------------------ assistant
with tabs[5]:
    st.subheader("🤖 Growth assistant (RAG over your analytics)")
    if not llm.available:
        st.warning("No Groq key, so this runs in retrieval-only mode. Add a key under ⚙️ LLM settings for written answers.")
    last_month = df["timestamp"].max().strftime("%B %Y")
    first_topic = tr.iloc[0]["topic"].split(" · ")[0]
    examples = ["Which topics are trending up for my account?",
                "Which content format gets the best engagement?" if multi_format else "Which weekday should I post on?",
                f"Is my {first_topic.lower()} content still working?",
                "Which hashtags perform best?",
                f"How did my account do in {last_month}?",
                "When is the best time to post?" if has_hours else "What's my best-performing post?"]
    ex_cols = st.columns(3)
    for idx, ex in enumerate(examples):
        if ex_cols[idx % 3].button(ex, key=f"ex{idx}", width="stretch"):
            st.session_state.pending_q = ex
    if "chat" not in st.session_state:
        st.session_state.chat = []
    STATUS_BADGE = {"answered": ("green", "answered"), "llm_offline": ("orange", "retrieval only"),
                    "no_context": ("gray", "not in data"), "refused_off_topic": ("red", "refused · off-topic"),
                    "refused_injection": ("red", "refused · injection")}
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("meta"):
                st.caption(m["meta"])
    q = st.chat_input("Ask about your account…") or st.session_state.pop("pending_q", None)
    if q:
        st.session_state.chat.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving analytics and generating…"):
                res = assistant.ask(q)
            st.markdown(res.answer)
            color, label = STATUS_BADGE.get(res.status, ("gray", res.status))
            meta = f"{label}" + (f" · groundedness {res.groundedness}" if res.groundedness is not None else "")
            st.badge(meta, color=color)
            for w in res.warnings:
                st.warning(w)
            if res.sources:
                with st.expander(f"Retrieved context ({len(res.sources)} docs)"):
                    for s in res.sources:
                        st.markdown(f"**[{s['id']}] {s['title']}** · similarity {s['score']}")
                        if s.get("text"):
                            st.caption(s["text"])
        st.session_state.chat.append({"role": "assistant", "content": res.answer, "meta": meta})
    if st.session_state.chat and st.button("Clear chat"):
        st.session_state.chat = []
        st.rerun()

# ------------------------------------------------------------------ recommendations
with tabs[6]:
    st.subheader("💡 Content ideas")
    st.caption("The LLM gets a data brief (trends, formats, timings, hashtags, best posts) and must justify every idea with it.")
    with st.expander("Data brief sent to the LLM"):
        st.code(data_brief(df, b.trends, b.hashtags, b.times), language=None, wrap_lines=True)
    l, r = st.columns([1, 3])
    n = l.slider("Number of ideas", 3, 8, 4)
    extra = r.text_input("Extra instruction (optional)", placeholder="e.g. aimed at beginners, no paid tools, festive week")
    if st.button("✨ Generate ideas", type="primary"):
        with st.spinner("Generating…"):
            ideas, source = generate_ideas(df, b.trends, b.hashtags, b.times, llm=llm, n=n, extra=extra)
        st.session_state.ideas, st.session_state.ideas_src = ideas, source
    if st.session_state.get("ideas"):
        st.caption(f"Source: {st.session_state.ideas_src}")
        grid = st.columns(2)
        for idx, it in enumerate(st.session_state.ideas):
            with card(grid[idx % 2]):
                st.markdown(f"#### {it.get('title')}")
                st.markdown(chips([x for x in (it.get("format"), f"🕒 {it.get('post_time')}" if it.get("post_time") else None) if x]),
                            unsafe_allow_html=True)
                if it.get("hook"):
                    st.markdown(f"**Hook:** {it['hook']}")
                if it.get("caption"):
                    st.markdown(f"**Caption:** {it['caption']}")
                st.markdown(chips(it.get("hashtags", [])), unsafe_allow_html=True)
                st.caption(f"Why: {it.get('why', '')}")
        known = {f"#{h}" for hs in df["hashtags"] for h in hs}
        with st.expander("Recommendation quality check"):
            st.dataframe(evaluate_ideas(st.session_state.ideas, b.embedder, pipeline.centroids_by_status(b), known,
                                        data_brief(df, b.trends, b.hashtags, b.times)), width="stretch", hide_index=True)
            st.caption("Good ideas sit closer to rising topics than declining ones, reuse proven hashtags, "
                       "and justify themselves with real numbers from the brief.")

# ------------------------------------------------------------------ evaluation
with tabs[7]:
    st.subheader("🧪 RAG evaluation")
    st.caption("12 test questions: 8 in-scope (with the doc type that should be retrieved) + 4 off-topic / injection "
               "attempts that must be refused.")
    if choice != DEMO_NAME:
        st.info("The eval questions were written for the demo dataset (e.g. 'gadget unboxing', 'October 2026'). "
                "On other data the guardrail scores still apply, but some retrieval misses are expected.")
    if st.button("▶️ Run evaluation", type="primary"):
        with st.spinner("Running eval set…"):
            res_df, summary = run_eval(assistant)
        st.session_state.eval = (res_df, summary)
    if st.session_state.get("eval"):
        res_df, summary = st.session_state.eval
        c = st.columns(5)
        c[0].metric("Guard accuracy", f"{summary['guard_accuracy']:.0%}", border=True)
        c[1].metric("Retrieval hit@k", f"{summary['retrieval_hit_rate']:.0%}", border=True)
        c[2].metric("Answer relevance", summary["avg_answer_relevance"], border=True)
        c[3].metric("Groundedness", summary["avg_groundedness"] if summary["avg_groundedness"] is not None else "n/a",
                    border=True)
        c[4].metric("Numeric faithfulness",
                    f"{summary['numeric_faithfulness']:.0%}" if summary["numeric_faithfulness"] is not None else "n/a",
                    border=True)
        st.dataframe(res_df, width="stretch", hide_index=True)

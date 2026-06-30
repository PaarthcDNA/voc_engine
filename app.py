"""
app.py — Phase 4: Frontend Application

Streamlit app with two tabs:
  1. MoR Dashboard — KPIs, Plotly bar chart by product_surface, word cloud of
     negative/bug feedback, and a filtered actionable-categories dataframe.
  2. RAG Chat — retrieves relevant complaints from ChromaDB and asks Groq to
     synthesize a conversational answer with cited source links.

Run:  streamlit run app.py
"""

import os
import re
import json

import streamlit as st

# --- Secrets bridge ---------------------------------------------------------
# On Streamlit Community Cloud there is no .env file; secrets are entered in the
# app's Secrets UI. Mirror them into os.environ BEFORE importing the project
# modules below, which read keys via os.getenv() at import time.
_SECRET_KEYS = (
    "GROQ_API_KEY", "GROQ_MODEL", "GITHUB_TOKEN", "GITHUB_MAX_ISSUES",
    "GROQ_SLEEP", "CHROMA_EPHEMERAL",
    "REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET", "REDDIT_USER_AGENT",
)
try:
    for _k in _SECRET_KEYS:
        if _k in st.secrets and not os.environ.get(_k):
            os.environ[_k] = str(st.secrets[_k])
except Exception:
    pass  # no secrets.toml locally — modules fall back to .env / defaults

import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS
from dotenv import load_dotenv

import db
import processor
import pipeline

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")  # or llama-3.3-70b-versatile

# Any LLM-assigned (non-Uncategorized) category counts as actionable signal.
# Kept in sync with the processor's generic SaaS taxonomy.
ACTIONABLE_CATEGORIES = processor.VALID_CATEGORIES

# Generic words to strip from the word cloud on top of standard stopwords.
EXTRA_STOPWORDS = {
    "use", "using", "used", "app", "issue", "issues", "would", "could",
    "one", "will", "need", "want", "really", "thing", "things", "way",
    "make", "get", "got", "im", "ive", "dont", "doesnt", "https", "http",
    "com", "www",
}

st.set_page_config(page_title="SaaS VoC Engine", layout="wide")


# --- Data -------------------------------------------------------------------

@st.cache_data(ttl=300)
def load_dataframe():
    """Pull all metadata from ChromaDB into a DataFrame."""
    rows = db.get_all_metadata()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    for col in ["category", "product_surface", "source", "url", "text"]:
        if col not in df.columns:
            df[col] = ""
    if "sentiment_score" not in df.columns:
        df["sentiment_score"] = 0.0
    return df


SUMMARY_PATH = os.path.join(db.DATA_DIR, "summary.json")


@st.cache_data(ttl=300)
def get_summary(tool_name):
    """Top-5 issue pointers for the active tool. Reads the persisted summary
    written by the pipeline; if missing/stale, generates it live from the
    indexed data and caches it to disk."""
    # 1) Use the persisted summary if it matches the active tool.
    try:
        with open(SUMMARY_PATH, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("tool") == tool_name and data.get("issues"):
            return data["issues"]
    except (OSError, ValueError):
        pass

    # 2) Fallback: generate from whatever is currently in ChromaDB.
    rows = db.get_all_metadata()
    if not rows:
        return []
    issues = processor.summarize_top_issues(rows, tool_name=tool_name, n=5)
    if issues:
        try:
            with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
                json.dump({"tool": tool_name, "issues": issues}, f,
                          indent=2, ensure_ascii=False)
        except OSError:
            pass
    return issues


# --- Groq RAG ---------------------------------------------------------------

def groq_synthesize(question, retrieved, tool_name=None):
    """Pass retrieved complaint texts + the question to Groq for a synthesized
    answer. Returns the generated string (or an error message)."""
    if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
        return ("⚠️ GROQ_API_KEY is not set in .env, so I can't synthesize an "
                "answer. The retrieved sources are shown below.")

    context = "\n\n".join(
        f"[{i+1}] (source: {r.get('source')}) {r.get('text', '')[:800]}"
        for i, r in enumerate(retrieved)
    )

    subject = f"the SaaS tool '{tool_name}'" if tool_name else "a SaaS developer tool"
    system = (
        f"You are a product analyst assistant for {subject}. "
        "Using ONLY the developer feedback snippets provided as context, write "
        "a concise, synthesized answer to the question. Cite snippets inline "
        "like [1], [2]. If the context doesn't cover it, say so plainly."
    )
    user = f"Question: {question}\n\nContext snippets:\n{context}"

    try:
        from groq import Groq
        client = Groq(api_key=GROQ_API_KEY)
        resp = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.3,
        )
        return resp.choices[0].message.content.strip()
    except Exception as exc:
        return f"⚠️ Groq error: {exc}\n\nRetrieved sources are shown below."


# --- Dashboard tab ----------------------------------------------------------

def render_dashboard(df, tool_name=None):
    st.header("📊 Feedback Dashboard")

    if df.empty:
        st.warning("No data found in ChromaDB. Enter a SaaS tool name in the "
                   "sidebar and click **Run analysis** to populate it.")
        return

    actionable = df[df["category"].isin(ACTIONABLE_CATEGORIES)]

    col1, col2 = st.columns(2)
    col1.metric("Total Developer Issues Analyzed", len(df))
    col2.metric("Total Actionable Friction Points", len(actionable))

    st.divider()

    # Bar chart by product_surface (exclude Uncategorized/empty).
    st.subheader("Complaints by Product Surface")
    surface_df = df[~df["product_surface"].isin(["Uncategorized", "", None])]
    if surface_df.empty:
        st.info("No categorized product-surface data yet.")
    else:
        counts = (surface_df["product_surface"].value_counts()
                  .rename_axis("product_surface").reset_index(name="count"))
        fig = px.bar(counts, x="product_surface", y="count",
                     color="product_surface", title="Friction by Product Surface")
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Count")
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Top-5 issues summary board (above the word cloud).
    label = f"📌 Top 5 Issues" + (f" — {tool_name}" if tool_name else "")
    st.subheader(label)
    summary = get_summary(tool_name)
    if summary:
        with st.container(border=True):
            for i, issue in enumerate(summary, 1):
                st.markdown(f"**{i}.** {issue}")
    elif not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
        st.info("Set GROQ_API_KEY in `.env` to generate the top-issues summary.")
    else:
        st.info("No summary yet — analyze a tool from the sidebar.")

    st.divider()

    # Word cloud from negative / bug feedback.
    st.subheader("🔎 Visual Symptom Tracker")
    negative = df[
        (df["sentiment_score"] < -0.15)
        | (df["category"].isin(ACTIONABLE_CATEGORIES))
    ]
    text_blob = " ".join(negative["text"].astype(str).tolist())
    text_blob = re.sub(r"http\S+", " ", text_blob)  # strip URLs

    if text_blob.strip():
        stopwords = set(STOPWORDS) | EXTRA_STOPWORDS
        wc = WordCloud(width=1000, height=400, background_color="white",
                       stopwords=stopwords, collocations=False).generate(text_blob)
        fig_wc, ax = plt.subplots(figsize=(12, 5))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        st.pyplot(fig_wc)
    else:
        st.info("Not enough negative/bug feedback to build a word cloud yet.")

    st.divider()

    # Actionable dataframe.
    st.subheader("Categorized Issues")
    if actionable.empty:
        st.info("No categorized issues yet.")
    else:
        cols = ["source", "category", "product_surface", "sentiment_score",
                "engagement", "url", "text"]
        cols = [c for c in cols if c in actionable.columns]
        st.dataframe(actionable[cols], use_container_width=True, hide_index=True)


# --- RAG chat tab -----------------------------------------------------------

def render_chat(tool_name=None):
    st.header("💬 RAG Chat")
    subject = f"**{tool_name}**" if tool_name else "the analyzed tool"
    st.caption(f"Ask about developer feedback for {subject}, e.g. "
               "\"What are the most common bugs developers report?\"")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Ask a question about developer feedback...")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving complaints and synthesizing..."):
            retrieved = db.query_reviews(prompt, n_results=5)
            answer = groq_synthesize(prompt, retrieved, tool_name)

        st.markdown(answer)

        # Cited sources.
        if retrieved:
            st.markdown("**Sources:**")
            for i, r in enumerate(retrieved):
                url = r.get("url") or ""
                src = r.get("source", "unknown")
                snippet = (r.get("text", "")[:120] + "...").replace("\n", " ")
                if url:
                    st.markdown(f"- [{i+1}] `{src}` — [{snippet}]({url})")
                else:
                    st.markdown(f"- [{i+1}] `{src}` — {snippet}")

    st.session_state.messages.append({"role": "assistant", "content": answer})


# --- Sidebar: analyze any SaaS tool -----------------------------------------

def render_sidebar():
    """Tool-name input that runs the full pipeline live. Returns nothing;
    triggers a rerun on success."""
    with st.sidebar:
        st.header("🔍 Analyze a SaaS tool")
        st.caption("Type any tool name. It's matched to GitHub repos, whose "
                   "issues are scraped, categorized, and indexed.")
        tool = st.text_input("SaaS tool name",
                             placeholder="e.g. Supabase, Vercel, Notion")
        max_repos = st.slider("GitHub repos to scan", 1, 5, 3)

        if st.button("🚀 Run analysis", type="primary", use_container_width=True):
            if not tool.strip():
                st.warning("Enter a tool name first.")
            else:
                status = st.status(f"Analyzing '{tool}'…", expanded=True)
                result = pipeline.run_for_tool(
                    tool.strip(), max_repos=max_repos,
                    progress=lambda m: status.write(m),
                )
                if result["ok"]:
                    status.update(label=f"✅ Analyzed '{result['tool']}'",
                                  state="complete")
                    st.success(f"Indexed {result['indexed']} issues from "
                               f"{len(result['repos'])} repos.")
                    st.caption("Repos: " + ", ".join(result["repos"]))
                    load_dataframe.clear()  # bust cached DataFrame
                    get_summary.clear()     # bust cached summary
                    st.rerun()
                else:
                    status.update(label="❌ Analysis failed", state="error")
                    st.error(result["error"])


# --- Main -------------------------------------------------------------------

def main():
    active_tool = pipeline.get_active_tool()
    render_sidebar()

    title = "🟢 Voice of the Consumer Engine"
    if active_tool:
        title += f" — {active_tool}"
    st.title(title)
    if active_tool:
        st.caption(f"Showing developer feedback analysis for **{active_tool}**. "
                   "Analyze a different tool from the sidebar.")
    else:
        st.caption("👈 Enter a SaaS tool name in the sidebar to get started.")

    df = load_dataframe()

    tab1, tab2 = st.tabs(["Dashboard", "RAG Chat"])
    with tab1:
        render_dashboard(df, active_tool)
    with tab2:
        render_chat(active_tool)


if __name__ == "__main__":
    main()

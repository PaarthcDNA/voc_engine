# SaaS Voice-of-the-Consumer Engine

Type **any SaaS tool's name** and get an instant Voice-of-the-Consumer report.
The app finds the tool's GitHub repos, scrapes their issues, runs a cost-efficient
**hybrid NLP pipeline** (VADER + keyword gate + Groq LLM), stores vectors in
**ChromaDB**, and serves a **Streamlit** dashboard: KPIs, a top-5 issues summary
board, a product-surface chart, a word cloud, and a **RAG chat**.

> Originally built for Dodo Payments (a B2B Merchant-of-Record SaaS); now
> generalized to analyze any developer tool with a generic SaaS taxonomy.

## How it works

```
You type "Supabase"
   │
scraper.py    GitHub repo search -> scrape issues        -> data/raw_data.json
processor.py  VADER score -> keyword/sentiment gate       -> data/processed_data.json
              -> Groq JSON extraction (generic taxonomy)
              -> Groq top-5 issue summary                 -> data/summary.json
db.py         sentence-transformers (all-MiniLM-L6-v2)    -> ChromaDB
app.py        Streamlit: Dashboard (+ summary board) + RAG Chat
pipeline.py   orchestrates the four steps for one tool name
```

**Generic taxonomy** — categories: `Bug, Feature Request, Performance, Docs,
UX/Usability, Auth/Security, Pricing/Billing`; surfaces: `API/SDK, Web UI, CLI,
Integrations, Docs, Performance`.

**Why the hybrid pipeline?** Developer feedback is often neutral in tone but
critical in nature, so pure sentiment misses real problems. We only spend an LLM
call when a record is negative (`sentiment_score < -0.15`) **or** contains a
technical keyword — keeping Groq usage and cost low.

## Run locally

```bash
py -3.12 -m venv venv          # 3.10–3.13 supported (verified on 3.13); avoid 3.14
venv\Scripts\activate          # Windows  (source venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
cp .env.example .env           # then fill in real keys (see below)
streamlit run app.py           # http://localhost:8501
```

In the sidebar, type a SaaS tool name and click **Run analysis**. Or run a tool
headless from the CLI:

```bash
python pipeline.py Supabase
```

### `.env` (local only)
```
GROQ_API_KEY=gsk_...                 # required
GITHUB_TOKEN=ghp_...                 # recommended (raises GitHub rate limit)
GROQ_MODEL=llama-3.1-8b-instant      # optional (default)
GITHUB_MAX_ISSUES=10                 # optional — issues per repo
GROQ_SLEEP=0.2                       # optional — seconds between Groq calls
# Reddit source is optional and currently bypassed in the per-tool path:
# REDDIT_CLIENT_ID=...  REDDIT_CLIENT_SECRET=...  REDDIT_USER_AGENT=...
```

## Deploy to Streamlit Community Cloud

The app is built to run as a public, stateless web app. ChromaDB can run fully
in-memory (set `CHROMA_EPHEMERAL=1`) since each analysis regenerates its data.

1. **Push to a public GitHub repo** (see "Publishing" below).
2. Go to **https://share.streamlit.io** → *Create app* → pick your repo, branch
   `main`, main file `app.py`.
3. Under **Advanced settings**, choose **Python 3.12** (or 3.13).
4. Open **Settings → Secrets** and paste (real values — see
   `.streamlit/secrets.toml.example`):
   ```toml
   GROQ_API_KEY     = "gsk_..."
   GITHUB_TOKEN     = "ghp_..."
   CHROMA_EPHEMERAL = "1"
   GROQ_MODEL       = "llama-3.1-8b-instant"
   GITHUB_MAX_ISSUES = "10"
   GROQ_SLEEP        = "0.2"
   ```
5. **Deploy.** First boot installs torch/ChromaDB and downloads the embedding
   model (~90 MB), so the first launch takes a couple of minutes.

⚠️ **Shared-key caveat:** the app is public and uses *your* Groq/GitHub keys for
every visitor. Anyone can trigger analyses that consume your Groq rate limit /
quota and your GitHub API budget. Use keys with limited scope, watch your usage,
and consider taking the app down if abused.

⚠️ **Shared state:** there is one ChromaDB per running app instance, so the
"active tool" is global — if one visitor analyzes a new tool, others see that
dataset too. Fine for a demo; not multi-tenant.

## Publishing (one-time, you run these)

```bash
cd voc_engine
git init && git add . && git commit -m "SaaS VoC Engine"
git branch -M main
git remote add origin https://github.com/<you>/<repo>.git
git push -u origin main
```
`.env`, `venv/`, `data/`, and `.streamlit/secrets.toml` are gitignored, so no
secrets or local data are published.

## Project structure
```
voc_engine/
├── requirements.txt          # CPU-only torch pinned for Cloud
├── .env                      # local secrets (gitignored)
├── .streamlit/
│   └── secrets.toml.example  # template for Cloud secrets
├── .gitignore
├── README.md
├── scraper.py                # GitHub repo search + issue scrape
├── processor.py              # VADER + Groq categorize + top-5 summary
├── db.py                     # embeddings + ChromaDB (persistent or ephemeral)
├── app.py                    # Streamlit dashboard + RAG chat
├── pipeline.py               # run_for_tool() orchestrator
└── data/                     # JSON + ChromaDB + summary.json (gitignored)
```

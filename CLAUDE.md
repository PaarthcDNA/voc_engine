# CLAUDE.md — Dodo Payments B2B VoC Engine

Working notes + progress log for this project. Read this first when resuming.

## What this project is
A Voice-of-the-Consumer pipeline + Streamlit dashboard. Originally scoped to
Dodo Payments (a B2B MoR SaaS), it is now **generalized to analyze ANY SaaS
tool by name** (added 2026-06-30): type a tool name → GitHub repo-search finds
its repos → scrape issues → hybrid NLP (VADER + keyword gate + Groq LLM with a
generic SaaS taxonomy) → local ChromaDB → dashboard (KPIs, Plotly chart, word
cloud) + RAG chat. See `README.md` for usage; this file tracks state/decisions.

## ⭐ Headline feature: "Analyze any SaaS tool" (2026-06-30)
- **Entry points**: sidebar box in the dashboard ("🔍 Analyze a SaaS tool" →
  type name → Run analysis, streams progress + reruns), or CLI
  `venv\Scripts\python.exe pipeline.py <tool name>`.
- **`pipeline.py`** (new orchestrator) `run_for_tool(name)`:
  search repos → scrape → process → `db.reset_collection()` → index. Tracks the
  current dataset in `data/active_tool.txt` (read by `pipeline.get_active_tool()`
  and shown in the dashboard title).
- **Repo discovery**: `scraper.search_github_repos(name)` hits
  `/search/repositories?q=<name> in:name,description&sort=stars`, skips archived /
  issues-disabled / zero-issue repos, returns top N (default 3). Heuristic — a
  generic name can pull a near-match (e.g. Supabase also surfaced
  `illacloud/illa-builder`). The chosen repos are shown after each run.
- **Generic SaaS taxonomy** (replaced the payments enums; user-chosen):
  categories `[Bug, Feature Request, Performance, Docs, UX/Usability,
  Auth/Security, Pricing/Billing]`; surfaces `[API/SDK, Web UI, CLI,
  Integrations, Docs, Performance]`. Tool name is injected into the Groq prompt
  via `processor.build_system_prompt(tool_name)` for grounding.
- **Replace semantics**: each run wipes the prior dataset (single active tool),
  matching "give me the results for the tool I name."
- **📌 Top-5 Issues summary board** (added 2026-06-30): an LLM-written summary of
  the top 5 recurring issues for the tool, shown above the word cloud.
  `processor.summarize_top_issues(records, tool_name, n=5)` feeds the most
  actionable/negative feedback to Groq → strict JSON `{"issues": [...]}`. The
  pipeline persists it to `data/summary.json`; the dashboard reads that and
  falls back to live generation (cached) if it's missing/stale for the active
  tool. Renders in a bordered container via `app.get_summary()`.
- **Verified**: Supabase → 3 repos → 30 issues → 29/30 categorized
  (Bug 23, Feature Request 5, Auth/Security 1; surfaces API/SDK 19, Web UI 6,
  Docs 2, CLI 1). Generic taxonomy confirmed meaningful on a non-payments tool.

## Status: ALL 4 PHASES BUILT & VERIFIED ✅ — FULL LLM RUN DONE (as of 2026-06-30)

| Phase | File | Status |
|-------|------|--------|
| 1. Ingestion | `scraper.py` | ✅ Built + pagination bug fixed. Live: 30 unique GitHub issues (authenticated). |
| 2. Hybrid NLP | `processor.py` | ✅ Built + Groq model fixed. Live: 24 real Groq LLM calls succeeded. |
| 3. Vector store | `db.py` | ✅ Built. Live: 30 records embedded + queried. |
| 4. Frontend | `app.py` | ✅ Built. Streamlit server boots & serves (health 200). |

### Last live end-to-end run (REAL Groq + GitHub keys — full functionality) — MVP sizing
- Scraped **30 unique** GitHub issues (3 Stripe SDK repos, 10 each) → `data/raw_data.json`
- Processed all 30 with VADER + **24 live Groq LLM calls** → `data/processed_data.json`
- Indexed **30** records into ChromaDB (`./data`)
- LLM categories populated: **21 actionable friction points** (`API Integration Bug: 21`,
  `Uncategorized: 9`); surfaces `Webhooks/SDK: 15`, `Usage-Based Billing: 2`,
  `Overlay Checkout: 2` → bar chart + actionable KPI now non-empty.
- Dashboard launched at http://localhost:8501 (health check OK)

### Keys (as of this run)
- `GROQ_API_KEY` ✅ real · `GITHUB_TOKEN` ✅ real · Reddit creds ❌ still placeholder
  (scraper skips Reddit gracefully → GitHub-only source for now).

## Environment (IMPORTANT)
- **Use the existing venv** — do NOT recreate. Built on **Python 3.13.14**:
  `C:\Users\pczep\voc_engine\venv\`
- Run commands with the venv interpreter directly, e.g.:
  - `venv\Scripts\python.exe scraper.py`
  - `venv\Scripts\python.exe processor.py`
  - `venv\Scripts\python.exe db.py`
  - `venv\Scripts\streamlit.exe run app.py`
- System has Python 3.13 and 3.14 only (no 3.11/3.12). **Avoid 3.14** — native
  deps (chromadb/torch) may lack 3.14 wheels. 3.13 is verified working.
- All deps already installed in the venv (`requirements.txt`).

## MVP run knobs (env-configurable, added 2026-06-30)
The pipeline defaults to a fast MVP size. Override via env vars for a full run:
- `GITHUB_MAX_ISSUES` — issues pulled per repo. **Default 10** (was hardcoded 100).
  Single page per repo at this size → no pagination sleeps → fast.
- `GROQ_SLEEP` — seconds between Groq calls. **Default 0.2** (was 1). Raise for
  large batches if you hit Groq rate limits.
- A full-size run (~original behavior): set `GITHUB_MAX_ISSUES=100 GROQ_SLEEP=1`.

## ⚠️ NEXT STEP TO RESUME: add Reddit creds (Groq + GitHub already set)
`GROQ_API_KEY` and `GITHUB_TOKEN` are **real** in `.env`. Only Reddit is still
placeholder — fill these to add the Reddit source:
- `REDDIT_CLIENT_ID` / `REDDIT_CLIENT_SECRET` / `REDDIT_USER_AGENT`
  → https://www.reddit.com/prefs/apps (type: script)

Re-run the pipeline in order (db.py clears+re-indexes from processed_data.json):
```
venv\Scripts\python.exe scraper.py
venv\Scripts\python.exe processor.py
venv\Scripts\python.exe db.py
venv\Scripts\streamlit.exe run app.py
```

## What works WITHOUT keys (current state)
- GitHub scrape (unauthenticated, rate-limited to ~60 req/hr)
- VADER sentiment scoring + keyword/sentiment LLM gate
- Embeddings (all-MiniLM-L6-v2) + ChromaDB storage + semantic retrieval
- Dashboard: Total Issues KPI, word cloud, RAG retrieval w/ source links

## LLM features — NOW LIVE (GROQ_API_KEY is set as of 2026-06-30)
These were sparse without a key; the real-key run populated them:
- Product-surface Plotly bar chart (LLM `product_surface`) ✅
- "Total Actionable Friction Points" KPI + actionable table (LLM `category`) ✅
- RAG chat *synthesis* (conversational answer via Groq) ✅

## Bugs fixed 2026-06-30 (real-key run)
- **Groq model decommissioned**: default `llama3-8b-8192` was retired → every LLM
  call silently fell back to `Uncategorized`. Fixed default to
  **`llama-3.1-8b-instant`** in `processor.py` (override via `GROQ_MODEL`). Confirm
  current model ids via `c.models.list()` if it ever 400s again. Alt: `llama-3.3-70b-versatile`.
- **Scraper variable `per_page` → duplicate ids**: the GitHub loop set
  `per_page = min(per_page, max_issues - collected)`, so after PRs were filtered
  it paginated with a *shrinking* window that overlapped previous pages and
  returned the same issues twice (30 scraped → only 12 unique). Fixed to a
  **constant `per_page=100`** in `scraper.py`. Now 30 scraped → 30 unique. (This
  is the root cause behind the old "135 raw → 67 unique" collapse that the db.py
  de-dup was masking.)
- **Second copy of the dead model in `app.py`**: the RAG chat (`groq_synthesize`)
  had its OWN `GROQ_MODEL` default still set to `llama3-8b-8192`, so retrieval
  worked but synthesis errored in the chat tab even after `processor.py` was
  fixed. Fixed to `llama-3.1-8b-instant`. LESSON: the model id lives in BOTH
  `processor.py` and `app.py` — keep them in sync (or centralize via `GROQ_MODEL`
  in `.env`).
- **Stale ChromaDB segment folders**: re-indexing leaves orphaned `data/<uuid>/`
  HNSW dirs behind (Chroma doesn't always GC them). Cleaned up 2026-06-30 — keep
  only the uuid folder(s) referenced in `chroma.sqlite3`'s `segments` table; the
  rest are safe to delete **after stopping Streamlit** (running app mmaps them →
  "device busy" on Windows).

## Key design decisions / gotchas (so we don't relitigate)
- **LLM gate**: escalate to Groq if `sentiment_score < -0.15` OR text has a
  generic dev-feedback keyword (`bug, crash, error, fail, broken, slow, missing,
  regression, feature, request, docs…` — see `LLM_KEYWORDS`). Generalized from
  the old payments-specific keyword set when the taxonomy went generic.
- **Strict JSON from Groq**: `temperature=0` + `response_format=json_object`;
  out-of-enum values are coerced to `Uncategorized` in `_validate_extraction`.
- **ChromaDB rejects `None` metadata** → `_clean_metadata()` maps null→
  "Uncategorized"/""/0.
- **Duplicate-ID handling**: `db.index_records()` de-dupes by `id` before upsert
  as a safety net. NOTE: the *root cause* of the duplicates (variable `per_page`
  in the scraper) is now fixed — see "Bugs fixed 2026-06-30" above. De-dup stays
  as defense-in-depth.
- **URL field**: scraper stores GitHub `html_url` / Reddit `permalink` so RAG
  chat can cite real links. (Extends the PRD's base schema by one field.)
- Rate limiting: `GROQ_SLEEP` between Groq calls (default **0.2s**, env-tunable);
  `time.sleep(2)` between scraper pages (only triggers on multi-page repos).
- Embeddings are computed explicitly with sentence-transformers and passed to
  Chroma (don't rely on Chroma's default embedder — keeps query/doc models in sync).

## Files
```
voc_engine/
├── CLAUDE.md         <- this file (progress log)
├── README.md         <- setup + usage docs
├── requirements.txt
├── .env              <- Groq + GitHub keys REAL; Reddit still placeholder
├── .gitignore        <- ignores .env, venv/, data/
├── scraper.py        Phase 1 — GitHub scrape + search_github_repos() + scrape_for_tool()
├── processor.py      Phase 2 — VADER + Groq, generic SaaS taxonomy, tool-aware prompt
├── db.py             Phase 3 — has dedup fix + reset_collection()
├── app.py            Phase 4 — dashboard + sidebar tool analyzer + RAG chat
├── pipeline.py       Orchestrator — run_for_tool(name), get_active_tool()
├── venv/             Python 3.13 env, deps installed
└── data/             raw/processed JSON, ChromaDB, active_tool.txt, summary.json
```

## Open questions / possible next tasks
- ✅ DONE: real `GROQ_API_KEY` added → bar chart, actionable KPI, RAG synthesis live.
- ✅ DONE: generalized to analyze any SaaS tool by name (`pipeline.py` + sidebar).
- ✅ DONE: orchestrator built (`pipeline.py` chains search→scrape→process→index).
- Add Reddit creds to bring in the Reddit source (only missing key now). Note:
  Reddit is currently bypassed entirely in the per-tool path (GitHub-only).
- Scale beyond MVP: `GITHUB_MAX_ISSUES=100 GROQ_SLEEP=1` for a fuller dataset.
- Centralize the Groq model id (it's duplicated in `processor.py` + `app.py`).
- Improve repo matching (e.g. prefer verified orgs) to reduce near-miss repos.

## Notes
- A Streamlit server may still be running on port 8501 from the last session.
  Stop it with: `Get-Process streamlit -ErrorAction SilentlyContinue | Stop-Process`

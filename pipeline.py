"""
pipeline.py — one-call orchestrator for a named SaaS tool.

run_for_tool("Supabase") will:
  1. Search the GitHub API for the tool's most-starred repos.
  2. Scrape their issues  -> data/raw_data.json
  3. Score + LLM-categorize them (generic SaaS taxonomy) -> data/processed_data.json
  4. Reset ChromaDB and re-index, so the dashboard now reflects this tool.

Usable from the CLI (`python pipeline.py Supabase`) or the Streamlit app
(imported and called with a `progress` callback to stream status to the UI).
"""

import os

import scraper
import processor
import db

DATA_DIR = scraper.DATA_DIR
ACTIVE_TOOL_PATH = os.path.join(DATA_DIR, "active_tool.txt")
SUMMARY_PATH = os.path.join(DATA_DIR, "summary.json")


def get_active_tool():
    """Return the tool name of the dataset currently in ChromaDB, if known."""
    try:
        with open(ACTIVE_TOOL_PATH, "r", encoding="utf-8") as f:
            return f.read().strip() or None
    except OSError:
        return None


def _save_active_tool(tool_name):
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(ACTIVE_TOOL_PATH, "w", encoding="utf-8") as f:
        f.write(tool_name)


def run_for_tool(tool_name, max_repos=3, github_max=None, progress=None):
    """
    Run the full pipeline for `tool_name`. Returns a result dict:
        {ok, tool, repos, raw, indexed, error}
    `progress` is an optional callable(str) used to stream status to a UI.
    """
    def log(msg):
        print(f"[pipeline] {msg}")
        if progress:
            progress(msg)

    tool_name = (tool_name or "").strip()
    if not tool_name:
        return {"ok": False, "error": "No tool name provided.", "repos": []}

    gh_max = github_max if github_max is not None else scraper.GITHUB_MAX_ISSUES

    log(f"Searching GitHub for repos matching '{tool_name}'…")
    repos = scraper.search_github_repos(tool_name, max_repos=max_repos)
    if not repos:
        return {"ok": False, "tool": tool_name, "repos": [],
                "error": f"No GitHub repos with open issues found for '{tool_name}'."}

    log(f"Scraping up to {gh_max} issues each from: {', '.join(repos)}")
    raw = scraper.fetch_github_issues(repos=repos, max_issues=gh_max)
    scraper.save_raw(raw)
    if not raw:
        return {"ok": False, "tool": tool_name, "repos": repos,
                "error": "Repos found, but no issues could be scraped."}

    log(f"Scoring sentiment + categorizing {len(raw)} records via Groq…")
    processed = processor.process_records(raw, tool_name=tool_name)
    with open(processor.PROCESSED_DATA_PATH, "w", encoding="utf-8") as f:
        import json
        json.dump(processed, f, indent=2, ensure_ascii=False)

    log("Resetting ChromaDB and indexing the new dataset…")
    db.reset_collection()
    col = db.index_records(processed)

    log("Summarizing the top issues…")
    issues = processor.summarize_top_issues(processed, tool_name=tool_name, n=5)
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        import json
        json.dump({"tool": tool_name, "issues": issues}, f,
                  indent=2, ensure_ascii=False)

    _save_active_tool(tool_name)
    indexed = col.count()
    log(f"Done. Indexed {indexed} unique issues for '{tool_name}'.")
    return {"ok": True, "tool": tool_name, "repos": repos, "raw": len(raw),
            "indexed": indexed, "summary": issues, "error": None}


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python pipeline.py <SaaS tool name>")
        raise SystemExit(1)
    result = run_for_tool(" ".join(sys.argv[1:]))
    print(result)

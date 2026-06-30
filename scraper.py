"""
scraper.py — Phase 1: Data Ingestion (B2B SaaS Focus)

Pulls developer feedback from:
  - GitHub Issues (open + closed) from payment-integration repos via the REST API
  - Reddit posts from SaaS founder subreddits via PRAW

Normalizes both into a standard schema and dumps to data/raw_data.json.

Standard record schema:
    {
        "source": "github" | "reddit",
        "id": <unique id>,
        "text": <content>,
        "date": <ISO 8601 date string>,
        "engagement": <github comments | reddit score>
    }
"""

import os
import json
import time
from datetime import datetime, timezone

import requests
from dotenv import load_dotenv

load_dotenv()

# --- Config -----------------------------------------------------------------

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

# Public repos used as proxies for "payment integration / MoR" developer feedback.
GITHUB_REPOS = [
    "stripe/stripe-python",
    "stripe/stripe-node",
    "stripe/stripe-react-native",
    "lemonsqueezy/lemonsqueezy.js",
]

# Subreddits where SaaS founders / indie devs hang out.
SUBREDDITS = ["SaaS", "indiehackers", "stripe"]

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RAW_DATA_PATH = os.path.join(DATA_DIR, "raw_data.json")

GITHUB_API = "https://api.github.com"
PAGE_SLEEP = 2  # seconds between paginated requests (avoid rate limits / IP blocks)

# MVP knob: issues pulled per repo. Small default keeps the full pipeline fast;
# override with GITHUB_MAX_ISSUES for a fuller run.
GITHUB_MAX_ISSUES = int(os.getenv("GITHUB_MAX_ISSUES", "10"))


# --- GitHub -----------------------------------------------------------------

def search_github_repos(tool_name, max_repos=3):
    """
    Discover the most relevant GitHub repos for a named SaaS tool via the
    GitHub repo-search API (ranked by stars). Returns a list of "owner/name"
    strings. Skips archived repos and repos that have issues disabled.
    """
    headers = _github_headers()
    params = {
        "q": f"{tool_name} in:name,description",
        "sort": "stars",
        "order": "desc",
        "per_page": 30,
    }
    try:
        resp = requests.get(f"{GITHUB_API}/search/repositories",
                            headers=headers, params=params, timeout=30)
    except requests.RequestException as exc:
        print(f"[github] repo search error for {tool_name!r}: {exc}")
        return []

    if resp.status_code != 200:
        print(f"[github] repo search {tool_name!r} returned "
              f"{resp.status_code}: {resp.text[:200]}")
        return []

    repos = []
    for item in resp.json().get("items", []):
        if item.get("archived"):
            continue
        if not item.get("has_issues", True):
            continue
        # Skip repos with no issues at all (nothing to analyze).
        if item.get("open_issues_count", 0) == 0:
            continue
        repos.append(item["full_name"])
        if len(repos) >= max_repos:
            break

    print(f"[github] '{tool_name}' -> {repos}")
    return repos


def _github_headers():
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if GITHUB_TOKEN and GITHUB_TOKEN != "your_github_token_here":
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    return headers


def fetch_github_issues(repos=None, max_issues=100):
    """
    Pull the latest `max_issues` issues (open + closed) per repo from the
    GitHub REST API. Pull requests are filtered out (the /issues endpoint
    returns PRs too).

    Returns a list of normalized records.
    """
    repos = repos or GITHUB_REPOS
    records = []
    headers = _github_headers()

    for repo in repos:
        print(f"[github] fetching issues from {repo} ...")
        collected = 0
        page = 1
        # Keep per_page CONSTANT across pages. Varying it (e.g. shrinking it as we
        # near max_issues) shifts the pagination window and makes GitHub return
        # overlapping issues, producing duplicate ids.
        per_page = 100

        while collected < max_issues:
            url = f"{GITHUB_API}/repos/{repo}/issues"
            params = {
                "state": "all",
                "per_page": per_page,
                "page": page,
                "sort": "created",
                "direction": "desc",
            }

            try:
                resp = requests.get(url, headers=headers, params=params, timeout=30)
            except requests.RequestException as exc:
                print(f"[github] request error for {repo}: {exc}")
                break

            if resp.status_code != 200:
                print(f"[github] {repo} returned {resp.status_code}: {resp.text[:200]}")
                break

            batch = resp.json()
            if not batch:
                break

            for issue in batch:
                # Skip pull requests — the issues endpoint includes them.
                if "pull_request" in issue:
                    continue

                title = issue.get("title") or ""
                body = issue.get("body") or ""
                text = f"{title}\n\n{body}".strip()
                if not text:
                    continue

                records.append({
                    "source": "github",
                    "id": f"github_{repo}_{issue.get('number')}",
                    "text": text,
                    "date": issue.get("created_at"),
                    "engagement": issue.get("comments", 0),
                    "url": issue.get("html_url"),
                })
                collected += 1
                if collected >= max_issues:
                    break

            # No more pages.
            if len(batch) < params["per_page"]:
                break

            page += 1
            time.sleep(PAGE_SLEEP)

        print(f"[github] collected {collected} issues from {repo}")

    return records


# --- Reddit -----------------------------------------------------------------

def _get_reddit_client():
    """Lazily build a read-only PRAW client. Imported here so the module can be
    used for GitHub-only runs without praw installed/configured."""
    import praw

    client_id = os.getenv("REDDIT_CLIENT_ID")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET")
    user_agent = os.getenv("REDDIT_USER_AGENT")

    if not all([client_id, client_secret, user_agent]):
        raise RuntimeError(
            "Missing Reddit credentials. Set REDDIT_CLIENT_ID, "
            "REDDIT_CLIENT_SECRET, and REDDIT_USER_AGENT in .env"
        )

    reddit = praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent,
    )
    reddit.read_only = True
    return reddit


def fetch_reddit_posts(subreddits=None, limit=50, time_filter="day"):
    """
    Scrape the top `limit` posts (default: top of the day) from each subreddit.

    Returns a list of normalized records.
    """
    subreddits = subreddits or SUBREDDITS

    try:
        reddit = _get_reddit_client()
    except Exception as exc:
        print(f"[reddit] skipping Reddit scrape: {exc}")
        return []

    records = []
    for sub in subreddits:
        print(f"[reddit] fetching top {limit} ({time_filter}) posts from r/{sub} ...")
        try:
            submissions = reddit.subreddit(sub).top(time_filter=time_filter, limit=limit)
            count = 0
            for post in submissions:
                text = f"{post.title}\n\n{post.selftext or ''}".strip()
                if not text:
                    continue

                records.append({
                    "source": "reddit",
                    "id": f"reddit_{post.id}",
                    "text": text,
                    "date": datetime.fromtimestamp(
                        post.created_utc, tz=timezone.utc
                    ).isoformat(),
                    "engagement": post.score,
                    "url": f"https://www.reddit.com{post.permalink}",
                })
                count += 1
            print(f"[reddit] collected {count} posts from r/{sub}")
        except Exception as exc:
            print(f"[reddit] error fetching r/{sub}: {exc}")
            continue

        time.sleep(PAGE_SLEEP)

    return records


# --- Orchestration ----------------------------------------------------------

def save_raw(records):
    """Write scraped records to data/raw_data.json."""
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(RAW_DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {len(records)} records to {RAW_DATA_PATH}")


def scrape_for_tool(tool_name, max_repos=3, github_max=GITHUB_MAX_ISSUES,
                    save=True):
    """
    Discover GitHub repos for an arbitrary SaaS tool name and scrape their
    issues. Returns (records, repos) so callers can report which repos were used.
    """
    repos = search_github_repos(tool_name, max_repos=max_repos)
    if not repos:
        print(f"[scraper] no repos found for {tool_name!r}")
        if save:
            save_raw([])
        return [], []

    records = fetch_github_issues(repos=repos, max_issues=github_max)
    if save:
        save_raw(records)
    return records, repos


def scrape_all(github_max=GITHUB_MAX_ISSUES, reddit_limit=50, save=True):
    """Run both scrapers, merge, and (optionally) dump to data/raw_data.json."""
    records = []
    records.extend(fetch_github_issues(max_issues=github_max))
    records.extend(fetch_reddit_posts(limit=reddit_limit))

    if save:
        save_raw(records)

    return records


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        # Usage: python scraper.py <SaaS tool name>
        scrape_for_tool(" ".join(sys.argv[1:]))
    else:
        scrape_all()

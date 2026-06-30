"""
processor.py — Phase 2: Hybrid NLP Pipeline

Reads data/raw_data.json and enriches each record:
  1. VADER sentiment scoring  -> adds "sentiment_score"
  2. Cost-saving LLM filter   -> only hit Groq when feedback is negative
                                 (compound < -0.15) OR contains B2B keywords.
  3. Groq LLM extraction      -> strict JSON {category, product_surface}
  4. Records that bypass the filter get null/Uncategorized fields.

Output is written to data/processed_data.json.
"""

import os
import json
import time

from dotenv import load_dotenv
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

load_dotenv()

# --- Config -----------------------------------------------------------------

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")  # or llama-3.3-70b-versatile

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RAW_DATA_PATH = os.path.join(DATA_DIR, "raw_data.json")
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, "processed_data.json")

SENTIMENT_THRESHOLD = -0.15
# Generic developer-feedback signals: escalate to the LLM when feedback is
# negative OR mentions one of these (covers bugs, perf, docs, feature asks).
LLM_KEYWORDS = [
    "bug", "crash", "error", "fail", "failed", "broken", "slow",
    "missing", "regression", "unable", "can't", "cannot", "doesn't",
    "feature", "request", "support", "docs", "documentation", "integration",
]

# Seconds between Groq calls. Groq's free tier is fast and the per-minute limit
# is generous for an MVP-sized batch, so default low; raise GROQ_SLEEP for big runs.
GROQ_SLEEP = float(os.getenv("GROQ_SLEEP", "0.2"))

# Generic SaaS feedback taxonomy — works for any developer tool.
VALID_CATEGORIES = [
    "Bug",
    "Feature Request",
    "Performance",
    "Docs",
    "UX/Usability",
    "Auth/Security",
    "Pricing/Billing",
]
VALID_SURFACES = [
    "API/SDK",
    "Web UI",
    "CLI",
    "Integrations",
    "Docs",
    "Performance",
]


def build_system_prompt(tool_name=None):
    """Build the extraction prompt, optionally grounded in a specific tool."""
    subject = (f"the SaaS developer tool '{tool_name}'" if tool_name
               else "a SaaS developer tool")
    return (
        f"You are a product analyst triaging user feedback about {subject}. "
        "Analyze the feedback and extract a strict JSON object with two fields:\n"
        '"category": Choose strictly from: [Bug, Feature Request, Performance, '
        "Docs, UX/Usability, Auth/Security, Pricing/Billing].\n"
        '"product_surface": Choose strictly from: [API/SDK, Web UI, CLI, '
        "Integrations, Docs, Performance].\n"
        "If the feedback is empty, off-topic, or you cannot tell, return "
        "'Uncategorized' for both. Respond with ONLY the JSON object, no extra text."
    )

_analyzer = SentimentIntensityAnalyzer()


# --- Sentiment --------------------------------------------------------------

def score_sentiment(text):
    """Return VADER compound score in [-1, 1]."""
    return _analyzer.polarity_scores(text or "")["compound"]


def needs_llm(text, sentiment_score):
    """
    B2B-adjusted gate: developer feedback is often neutral in tone but critical
    in nature, so we escalate to the LLM when the text is negative OR contains
    technical keywords.
    """
    if sentiment_score < SENTIMENT_THRESHOLD:
        return True
    lowered = (text or "").lower()
    return any(kw.lower() in lowered for kw in LLM_KEYWORDS)


# --- Groq extraction --------------------------------------------------------

def _get_groq_client():
    from groq import Groq

    if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
        raise RuntimeError("Missing GROQ_API_KEY in .env")
    return Groq(api_key=GROQ_API_KEY)


def _validate_extraction(data):
    """Coerce LLM output into valid enum values, falling back to Uncategorized."""
    category = data.get("category", "Uncategorized")
    surface = data.get("product_surface", "Uncategorized")
    if category not in VALID_CATEGORIES:
        category = "Uncategorized"
    if surface not in VALID_SURFACES:
        surface = "Uncategorized"
    return category, surface


def extract_with_groq(client, text, tool_name=None):
    """
    Send text to Groq and parse a strict JSON object.
    Returns (category, product_surface). Falls back to ('Uncategorized',
    'Uncategorized') on any API or JSON parsing error.
    """
    try:
        resp = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": build_system_prompt(tool_name)},
                {"role": "user", "content": (text or "")[:4000]},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content.strip()
        data = json.loads(content)
        return _validate_extraction(data)
    except json.JSONDecodeError as exc:
        print(f"[groq] JSON parse error, falling back to Uncategorized: {exc}")
        return "Uncategorized", "Uncategorized"
    except Exception as exc:
        print(f"[groq] API error, falling back to Uncategorized: {exc}")
        return "Uncategorized", "Uncategorized"


# --- Top-issues summary -----------------------------------------------------

def summarize_top_issues(records, tool_name=None, n=5):
    """
    Ask Groq to distill the TOP `n` recurring issues from the feedback records.
    Returns a list of short pointer strings (<= n). Returns [] if there's no
    GROQ_API_KEY, no usable text, or on any API/parse error.
    """
    if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
        return []

    # Prioritize negative / categorized (actionable) feedback, then the rest.
    def priority(r):
        actionable = r.get("category") not in (None, "Uncategorized", "")
        negative = r.get("sentiment_score", 0) < SENTIMENT_THRESHOLD
        return 0 if (actionable or negative) else 1

    ordered = sorted(records, key=priority)
    snippets = []
    for r in ordered[:40]:
        text = (r.get("text") or "").replace("\n", " ").strip()[:300]
        if text:
            snippets.append(f"- {text}")
    if not snippets:
        return []

    subject = f"the SaaS tool '{tool_name}'" if tool_name else "this SaaS tool"
    system = (
        f"You are a product analyst. Below is real developer feedback about "
        f"{subject}. Identify the TOP {n} most important and most recurring "
        "issues or themes. Respond with a STRICT JSON object of the form "
        '{"issues": ["...", "..."]} where each item is ONE concise sentence '
        "(max ~18 words) describing a distinct issue, ordered most to least "
        f"significant. Return at most {n} items and no extra text."
    )
    user = "Feedback:\n" + "\n".join(snippets)

    try:
        from groq import Groq
        client = Groq(api_key=GROQ_API_KEY)
        resp = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        data = json.loads(resp.choices[0].message.content)
        issues = data.get("issues", []) if isinstance(data, dict) else []
        return [str(x).strip() for x in issues if str(x).strip()][:n]
    except Exception as exc:
        print(f"[summary] error: {exc}")
        return []


# --- Pipeline ---------------------------------------------------------------

def process_records(records, tool_name=None):
    """Enrich each record with sentiment + (optionally) LLM category/surface."""
    client = None
    llm_calls = 0

    for i, rec in enumerate(records):
        text = rec.get("text", "")
        score = score_sentiment(text)
        rec["sentiment_score"] = score

        if needs_llm(text, score):
            if client is None:
                try:
                    client = _get_groq_client()
                except Exception as exc:
                    print(f"[processor] Groq unavailable: {exc}")
                    client = False  # sentinel: tried and failed

            if client:
                category, surface = extract_with_groq(client, text, tool_name)
                rec["category"] = category
                rec["product_surface"] = surface
                llm_calls += 1
                time.sleep(GROQ_SLEEP)  # respect free-tier rate limits
            else:
                rec["category"] = "Uncategorized"
                rec["product_surface"] = "Uncategorized"
        else:
            # Bypassed the LLM filter.
            rec["category"] = None
            rec["product_surface"] = None

        if (i + 1) % 25 == 0:
            print(f"[processor] processed {i + 1}/{len(records)} records "
                  f"({llm_calls} LLM calls)")

    print(f"[processor] done: {len(records)} records, {llm_calls} LLM calls")
    return records


def _read_active_tool():
    """Return the tool name saved by the pipeline, if any (for CLI runs)."""
    path = os.path.join(DATA_DIR, "active_tool.txt")
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip() or None
    except OSError:
        return None


def run(raw_path=RAW_DATA_PATH, out_path=PROCESSED_DATA_PATH, tool_name=None):
    with open(raw_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    if tool_name is None:
        tool_name = _read_active_tool()
    processed = process_records(records, tool_name=tool_name)

    os.makedirs(DATA_DIR, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(processed, f, indent=2, ensure_ascii=False)
    print(f"[processor] saved {len(processed)} records to {out_path}")
    return processed


if __name__ == "__main__":
    run()

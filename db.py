"""
db.py — Phase 3: Vectorization & Storage

- Initializes a local ChromaDB PersistentClient in ./data
- Collection: "dodo_voc_reviews"
- Embeds review text with sentence-transformers (all-MiniLM-L6-v2)
- Upserts documents with metadata (source, sentiment_score, category,
  product_surface, url, date, engagement) so the dashboard can filter.
- query_reviews(query_text, n_results=5) -> closest technical complaints
"""

import os
import json

import chromadb
from sentence_transformers import SentenceTransformer

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, "processed_data.json")
COLLECTION_NAME = "dodo_voc_reviews"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

# Lazily initialized singletons.
_model = None
_client = None
_collection = None


def get_model():
    global _model
    if _model is None:
        print(f"[db] loading embedding model: {EMBED_MODEL_NAME} ...")
        _model = SentenceTransformer(EMBED_MODEL_NAME)
    return _model


def get_client():
    global _client
    if _client is None:
        # CHROMA_EPHEMERAL=1 -> in-memory store (no disk writes). Good for a
        # shared/stateless deploy (e.g. Streamlit Community Cloud) where the
        # dataset is regenerated per tool and need not survive restarts.
        if os.getenv("CHROMA_EPHEMERAL", "").lower() in ("1", "true", "yes"):
            _client = chromadb.EphemeralClient()
        else:
            os.makedirs(DATA_DIR, exist_ok=True)
            _client = chromadb.PersistentClient(path=DATA_DIR)
    return _client


def get_collection():
    global _collection
    if _collection is None:
        _collection = get_client().get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def reset_collection():
    """Drop the collection so a fresh dataset fully replaces the old one."""
    global _collection
    try:
        get_client().delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # didn't exist yet
    _collection = None


def embed(texts):
    """Embed a list of strings -> list of float lists."""
    model = get_model()
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return embeddings.tolist()


def _clean_metadata(rec):
    """ChromaDB metadata values must be str/int/float/bool (no None)."""
    def safe(value, default):
        return default if value is None else value

    return {
        "source": safe(rec.get("source"), "unknown"),
        "sentiment_score": float(safe(rec.get("sentiment_score"), 0.0)),
        "category": safe(rec.get("category"), "Uncategorized"),
        "product_surface": safe(rec.get("product_surface"), "Uncategorized"),
        "url": safe(rec.get("url"), ""),
        "date": safe(rec.get("date"), ""),
        "engagement": int(safe(rec.get("engagement"), 0)),
    }


def index_records(records, batch_size=100):
    """Embed and upsert processed records into ChromaDB."""
    collection = get_collection()

    # Drop entries with empty text or missing id, and de-duplicate by id
    # (scrapers can return the same item across overlapping pages; ChromaDB
    # rejects duplicate ids within an upsert batch).
    seen = set()
    deduped = []
    for r in records:
        rid = r.get("id")
        if not r.get("text") or not rid or rid in seen:
            continue
        seen.add(rid)
        deduped.append(r)
    records = deduped
    if not records:
        print("[db] no records to index.")
        return collection

    total = len(records)
    for start in range(0, total, batch_size):
        batch = records[start:start + batch_size]
        ids = [r["id"] for r in batch]
        documents = [r["text"] for r in batch]
        metadatas = [_clean_metadata(r) for r in batch]
        embeddings = embed(documents)

        collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        print(f"[db] upserted {min(start + batch_size, total)}/{total}")

    print(f"[db] indexing complete. collection count: {collection.count()}")
    return collection


def query_reviews(query_text, n_results=5, where=None):
    """
    Return the closest matching technical complaints from ChromaDB.

    Returns a list of dicts: {id, text, distance, ...metadata}
    `where` is an optional ChromaDB metadata filter, e.g.
        {"product_surface": "Webhooks/SDK"}
    """
    collection = get_collection()
    query_embedding = embed([query_text])

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    hits = []
    ids = results.get("ids", [[]])[0]
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    for i in range(len(ids)):
        hit = {"id": ids[i], "text": docs[i], "distance": dists[i]}
        hit.update(metas[i] or {})
        hits.append(hit)
    return hits


def get_all_metadata():
    """Fetch all stored documents + metadata (used by the dashboard)."""
    collection = get_collection()
    data = collection.get(include=["documents", "metadatas"])
    rows = []
    ids = data.get("ids", [])
    docs = data.get("documents", [])
    metas = data.get("metadatas", [])
    for i in range(len(ids)):
        row = {"id": ids[i], "text": docs[i] if i < len(docs) else ""}
        row.update(metas[i] or {})
        rows.append(row)
    return rows


def run(processed_path=PROCESSED_DATA_PATH):
    with open(processed_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    return index_records(records)


if __name__ == "__main__":
    run()
    # quick smoke test
    print("\n[db] sample query: 'webhook signature verification failing'")
    for hit in query_reviews("webhook signature verification failing", n_results=3):
        print(f"  - ({hit['source']}, dist={hit['distance']:.3f}) "
              f"{hit['text'][:80]!r}")

import os
import numpy as np
import requests
import chromadb
from config import openai
from dotenv import load_dotenv

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
API_URL         = os.getenv("BASE_URL") + "/api/service/selected-supermarket-products/"
INDEX_DIR       = "./chroma_index"
COLLECTION_NAME = "products"
EMBED_MODEL     = "text-embedding-3-small"
EMBED_BATCH     = 100
CHROMA_BATCH    = 5000
# ─────────────────────────────────────────────────────────────────────────────

os.makedirs(INDEX_DIR, exist_ok=True)


# ── Dietary tag lists ─────────────────────────────────────────────────────────
# Used at INDEX time to tag each product, and at QUERY time to filter.

DIETARY_BLOCKLIST: dict[str, list[str]] = {
    "gluten-free": [
        "tarwe", "wheat", "gluten", "bloem", "spelt", "rogge", "gerst",
        "meel", "brood", "pasta", "noodles", "koekjes", "crackers",
        "biscuit", "crostini", "tortilla", "wraps", "pita", "naan",
        "bami", "nasi", "tagliatelle", "spaghetti", "macaroni",
    ],
    "vegan": [
        "vlees", "kip", "gehakt", "spek", "ham", "worst", "lam", "rund",
        "vis", "zalm", "tonijn", "garnalen", "haring",
        "kaas", "melk", "room", "boter", "yoghurt", "kwark",
        "ei", "eieren", "mayo", "mayonaise", "cheesecake",
    ],
    "vegetarian": [
        "vlees", "kip", "gehakt", "spek", "ham", "worst", "lam", "rund",
        "vis", "zalm", "tonijn", "garnalen", "haring",
    ],
    "dairy-free": [
        "melk", "kaas", "room", "boter", "yoghurt", "kwark",
        "mozzarella", "cheddar", "brie", "gouda", "cheesecake",
    ],
    "nut-free": [
        "noten", "pinda", "amandel", "cashew", "walnoot",
        "hazelnoot", "pistache", "pecan",
    ],
    "halal": [
        "spek", "bacon", "ham", "varken", "pork", "wijn", "bier", "alcohol",
    ],
}

ALL_TAGS = list(DIETARY_BLOCKLIST.keys())   # used to tag products at index time

def get_product_tags(product_name: str) -> dict:

    name_lower = product_name.lower()
    tags = {}
    for restriction, blocked_words in DIETARY_BLOCKLIST.items():
        key = f"safe_{restriction.replace('-', '_')}"
        # Product is safe for this restriction if name contains NONE of the blocked words
        is_safe = not any(word in name_lower for word in blocked_words)
        tags[key] = 1 if is_safe else 0
    return tags


# ── Fetch Discounted Products ─────────────────────────────────────────────────

def fetch_discounted_products() -> list[dict]:
    """Fetch all products, keep only discounted ones, add discount_pct."""
    try:
        resp = requests.get(
            API_URL,
            headers={"Authorization": f"Bearer {os.getenv('AUTH_TOKEN')}"},
            timeout=30,
        )
        resp.raise_for_status()
        all_products = resp.json()
    except Exception as e:
        print(f"[embeddings] API fetch failed: {e}")
        return []

    discounted = []
    for p in all_products:
        op = p.get("original_price")
        pr = p.get("price", 0)
        if op is not None and op > pr:
            p["discount_pct"] = round((1 - pr / op) * 100, 1)
            discounted.append(p)

    print(f"[embeddings] {len(all_products)} total → {len(discounted)} discounted")
    return discounted


# ── OpenAI Embeddings ─────────────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Embed texts via OpenAI, return as plain Python list of lists.
    ChromaDB expects list[list[float]], not numpy arrays.
    """
    all_embeddings = []

    for i in range(0, len(texts), EMBED_BATCH):
        batch = texts[i : i + EMBED_BATCH]
        resp  = openai.embeddings.create(model=EMBED_MODEL, input=batch)
        vecs  = [item.embedding for item in resp.data]
        all_embeddings.extend(vecs)

    # Normalise for cosine similarity (dot product on unit vectors)
    arr   = np.array(all_embeddings, dtype="float32")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    arr   = arr / np.clip(norms, 1e-10, None)

    return arr.tolist()   # ← ChromaDB needs list[list[float]], not ndarray


# ── Build & Save Index ────────────────────────────────────────────────────────

def build_index():

    products = fetch_discounted_products()
    if not products:
        print("[embeddings] No products to index.")
        return

    texts = [p["name"] for p in products]
    print(f"[embeddings] Embedding {len(products)} products via OpenAI …")
    vectors = embed_texts(texts)   # list[list[float]], already normalised

    # Fresh collection every rebuild
    client = chromadb.PersistentClient(path=INDEX_DIR)

    print(f"[Batch Size] {client.get_max_batch_size()}")
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},   # tell ChromaDB to use cosine distance
    )

    # Build metadata: product fields + dietary safety tags
    ids       = []
    metadatas = []
    for i, p in enumerate(products):
        pid = str(p.get("id", i))
        ids.append(pid)

        meta = {
            "product_id":     pid,
            "name":           p["name"],
            "price":          float(p.get("price", 0)),
            "original_price": float(p.get("original_price") or 0),
            "discount_pct":   float(p.get("discount_pct", 0)),
        }
        # Add dietary safety flags (1 = safe, 0 = not safe)
        meta.update(get_product_tags(p["name"]))
        metadatas.append(meta)

    i = 0
    batch_size = min(CHROMA_BATCH, len(ids))
    while i < len(ids):
        j = min(i + batch_size, len(ids))
        try:
            collection.add(
                ids=ids[i:j],
                documents=texts[i:j],
                embeddings=vectors[i:j],
                metadatas=metadatas[i:j],
            )
            i = j
        except Exception as e:
            msg = str(e)
            if "max batch size" in msg and batch_size > 1:
                batch_size = max(1, batch_size // 2)
                continue
            raise

    print(f"[embeddings] Saved {len(products)} vectors (dim={len(vectors[0])}) → {INDEX_DIR}")
    print(f"[embeddings] Sample metadata: {metadatas[0]}")


# ── Load Collection ───────────────────────────────────────────────────────────

_collection = None

def load_collection():
    global _collection
    if _collection is not None:
        return _collection

    if not os.path.exists(INDEX_DIR):
        raise FileNotFoundError("No ChromaDB index found. Run:  python embeddings_store.py")

    client      = chromadb.PersistentClient(path=INDEX_DIR)
    _collection = client.get_collection(COLLECTION_NAME)
    print(f"[embeddings] Loaded collection: {_collection.count()} products")
    return _collection


# ── Search ────────────────────────────────────────────────────────────────────

def build_where_filter(dietary: list[str]) -> dict | None:

    if not dietary:
        return None

    conditions = []
    for restriction in dietary:
        key = f"safe_{restriction.replace('-', '_')}"
        conditions.append({key: {"$eq": 1}})

    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def search_products(
    intent: dict,
    top_k: int = 15,
    min_similarity: float = 0.35,
) -> list[dict]:

    collection = load_collection()
    count = collection.count()
    if count == 0:
        raise FileNotFoundError("ChromaDB collection is empty. Rebuild the index.")

    # Step 1: build enriched query from parsed intent
    parts = [intent.get("search_query", "")]
    if intent.get("ingredients"):
        parts.append(" ".join(intent["ingredients"]))
    if intent.get("cuisine"):
        parts.append(intent["cuisine"])
    enriched_query = " ".join(filter(None, parts)).strip()
    print(f"[search] Query: '{enriched_query}'  dietary: {intent.get('dietary', [])}")

    # Step 2: embed the query
    query_vec = embed_texts([enriched_query])   # list[list[float]], shape (1, 1536)

    # Step 3: ChromaDB native query — vector search + dietary filter in ONE call
    where_filter = build_where_filter(intent.get("dietary", []))

    n_results = min(top_k * 2, count)
    if n_results <= 0:
        return []

    chroma_results = collection.query(
        query_embeddings = query_vec,
        n_results        = n_results,  # over-fetch for budget filter
        where            = where_filter,        # None = no filter (ChromaDB handles this)
        include          = ["metadatas", "distances"],
    )

    # Step 4: parse results + apply budget filter + final scoring
    max_budget   = intent.get("max_budget")
    metadatas    = chroma_results["metadatas"][0]     # [0] because single query
    distances    = chroma_results["distances"][0]     # cosine distance (0=identical, 2=opposite)

    print(f"[Distances] {distances[:5]} …  (showing top 5 of {len(distances)})")

   

    results = []
    for meta, dist in zip(metadatas, distances):
        # ChromaDB cosine distance → similarity: similarity = 1 - distance
        similarity = round(1.0 - dist, 4)

        if similarity < min_similarity:
            continue

        price = meta.get("price", 0)
        if max_budget is not None and price > max_budget:
            continue

        discount_score = meta.get("discount_pct", 0) / 100

        results.append({
            "id":               meta["product_id"],
            "name":             meta["name"],
            "price":            price,
            "original_price":   meta.get("original_price") or None,
            "discount_pct":     meta.get("discount_pct", 0),
            "similarity_score": similarity,
            # 95% relevance + 5% discount — discount is tiebreaker only
            "final_score":      round(0.95 * similarity + 0.05 * discount_score, 4),
        })

    results.sort(key=lambda x: x["final_score"], reverse=True)
    print(f"[search] {len(results)} results above threshold {min_similarity}")
    return results[:top_k]


# ── CLI test ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from query_parser import parse_query

    build_index()

    test_queries = [
       
        "make me a recipe for tonight, gluten free",

    ]

    for q in test_queries:
        print(f"\n{'='*55}")
        print(f"Query: '{q}'")
        intent  = parse_query(q)
        print(f"→ search_query: '{intent['search_query']}'  dietary: {intent['dietary']}")
        results = search_products(intent, top_k=3)
        for r in results:
            print(
                f"  [{r['final_score']:.3f} sim:{r['similarity_score']:.3f}]"
                f"  {r['name']}  €{r['price']}  (-{r.get('discount_pct', 0)}%)"
            )

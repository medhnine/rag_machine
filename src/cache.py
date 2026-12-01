import json
import hashlib

def create_cache_key(
    query: str,
    k: int,
    candidate_k: int,
    index_hash: str
) -> str:
    data = {
        "query": query,
        "k": k,
        "candidate_k": candidate_k,
        "index_hash": index_hash
    }

    saved = json.dumps(
        data,
        sort_keys=True
    )

    return hashlib.sha256(
        saved.encode("utf-8")
    ).hexdigest()
    
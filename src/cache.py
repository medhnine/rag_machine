import json
import hashlib

from src.models import MinimalSource
from pathlib import Path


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


def cache_exists(cache_key: str) -> bool:
    cache_path = Path("data/cache/queries") / f"{cache_key}.json"
    return cache_path.is_file()


def cache_save(
    cache_key: str,
    sources: list[MinimalSource]
) -> None:
    cache_dir = Path("data/cache/queries")
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    cache_path = cache_dir / f"{cache_key}.json"

    data = []
    for source in sources:
        data.append(source.model_dump())

    cache_path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )

def cache_load(cache_key: str) -> list[MinimalSource]:
    cache_path = Path("data/cache/queries") / f"{cache_key}.json"

    data = json.loads(
        cache_path.read_text(encoding="utf-8")
    )

    sources = [
        MinimalSource.model_validate(source)
        for source in data
    ]

    return sources
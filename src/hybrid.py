import bm25s


from src.cache import (
    create_cache_key,
    cache_exists,
    cache_load,
    cache_save,
)
from src.models import (
    RagDataset,
    MinimalSearchResults,
    StudentSearchResults,
    MinimalSource
)

from src.semantic import SemanticRetriever
from src.retriever import query_search

from src.utils import json_save, read_json_file, corpus_fingerprint
from typing import Sequence
from pathlib import Path


class HybridRetriever:
    def __init__(self) -> None:
        bm25_index = bm25s.BM25.load(
        "data/processed/index",
        load_corpus=True
    )

        self.index_hash = Path(
                "data/processed/semantic/corpus.sha256"
            ).read_text(encoding="utf-8").strip()

        current_hash = corpus_fingerprint(bm25_index.corpus)

        if current_hash != self.index_hash:
            raise ValueError(
                "BM25 corpus has changed. Run 'make semantic_index' again."
            )

        self.semantic: SemanticRetriever | None = None

        


    def search(
        self,
        query: str,
        k: int = 5,
        candidate_k: int = 20
    ) -> list[MinimalSource]:
        cache_key = create_cache_key(
            query=query,
            k=k,
            candidate_k=candidate_k,
            index_hash=self.index_hash
        )

        if cache_exists(cache_key=cache_key):
            return cache_load(cache_key=cache_key)

        if self.semantic is None:
            self.semantic = SemanticRetriever()

        bm25_results = query_search(
            query=query,
            k=candidate_k,
            id="hubrid",
            retriver=self.semantic.retriever
        )

        bm25_sources = bm25_results.retrieved_sources

        semantic_sources = self.semantic.semantic_search(query, candidate_k)

        hybrid_sources = rrf_fusion(
            bm25_sources,
            semantic_sources,
            k=k
        )
        cache_save(cache_key=cache_key, sources=hybrid_sources)    

        return hybrid_sources


def hybrid_dataset_search(
    dataset_path: str | Path,
    k: int = 5,
    candidate_k: int = 20,
    save_directory: str | Path = "data/output/hybrid",
) -> None:
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer")

    if (
        not isinstance(candidate_k, int)
        or isinstance(candidate_k, bool)
        or candidate_k < k
    ):
        raise ValueError("candidate_k must be an integer >= k")

    query_data = RagDataset.model_validate(
        read_json_file(dataset_path)
    )

    retriever = HybridRetriever()
    data = query_data.rag_questions
    minimal_Search_results_data = []
    for query in data:
        question_id = query.question_id
        question = query.question
        sources = retriever.search(
            query=question,
            k=k,
            candidate_k=candidate_k
        )
        minimal_Search_results_data.append(
            MinimalSearchResults(
                question_id=question_id,
                question=question,
                retrieved_sources=sources
            )
        )
    search_results = StudentSearchResults(
        search_results=minimal_Search_results_data,
        k=k
    )
    json_save(dataset_path, search_results, save_directory)


def rrf_fusion(
    bm25_sources: Sequence[MinimalSource],
    semantic_sources: Sequence[MinimalSource],
    k: int = 5
) -> list[MinimalSource]:
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer")

    scores: dict[tuple[str, int, int], float] = {}
    sources_by_key: dict[tuple[str, int, int], MinimalSource] = {}

    for rank, source in enumerate(bm25_sources, start=1):
        key = (
            source.file_path,
            source.first_character_index,
            source.last_character_index
        )
        scores[key] = scores.get(key, 0.0) + 1 / (60 + rank)
        sources_by_key[key] = source

    for rank, source in enumerate(semantic_sources, start=1):
        key = (
            source.file_path,
            source.first_character_index,
            source.last_character_index
        )
        scores[key] = scores.get(key, 0.0) + 1 / (60 + rank)
        sources_by_key[key] = source

    ranked_keys = sorted(
        scores,
        key=lambda key: scores[key],
        reverse=True
    )

    ranked_result: list[MinimalSource] = []

    for key in ranked_keys[:k]:
        ranked_result.append(sources_by_key[key])

    return ranked_result


# retriever = HybridRetriever()

# results = retriever.search(
#     query="How does PagedAttention manage GPU memory?",
#     k=5,
#     candidate_k=20
# )


# for rank, source in enumerate(results, start=1):
#     print(
#         rank,
#         source.file_path,
#         source.first_character_index,
#         source.last_character_index
#     )


# class A:
#     def __init__(self, file_path, first_character_index, last_character_index):
#         self.file_path = file_path
#         self.first_character_index = first_character_index
#         self.last_character_index = last_character_index
# K0 = A("data/raw/A", 4, 66)
# K1 = A("data/raw/B", 46, 66)
# K2 = A("data/raw/C", 466, 66)
# K3 = A("data/raw/D", 43, 66)
# K4 = A("data/raw/E", 42, 66)
# K5 = A("data/raw/F", 41, 66)

# result = rrf_fusion(
#     [K0, K1, K2],  # BM25: A, B, C
#     [K2, K0, K5],  # Semantic: C, A, F
#     k=3
# )

# for source in result:
#     print(source.file_path)

# hybrid_dataset_search(
#     dataset_path="data/datasets/UnansweredQuestions/dataset_code_public.json",
#     k=5,
#     candidate_k=20,
#     save_directory="data/output/hybrid_120"
# )
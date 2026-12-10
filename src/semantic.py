from sentence_transformers import SentenceTransformer
from src.retriever import results_manger
from pathlib import Path

from src.models import RagDataset, MinimalSearchResults
from src.models import StudentSearchResults, MinimalSource
from src.utils import json_save, read_json_file, corpus_fingerprint

import numpy as np
import bm25s


class SemanticRetriever:
    def __init__(self) -> None:
        self.retriever = bm25s.BM25.load(
            "data/processed/index",
            load_corpus=True
        )

        self.corpus = self.retriever.corpus

        semantic_dir = Path("data/processed/semantic")
        saved_hash = (
            semantic_dir / "corpus.sha256"
        ).read_text(encoding="utf-8").strip()

        current_hash = corpus_fingerprint(self.corpus)

        if saved_hash != current_hash:
            raise ValueError(
                "BM25 corpus has changed. Run 'make semantic_index' again."
            )

        self.embeddings = np.load("data/processed/semantic/embeddings.npy")

        self.model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2",
            device="cpu"
        )

        if self.embeddings.shape[0] != len(self.corpus):
            raise ValueError("incomplete embedding index")


    def semantic_search(
        self,
        query: str,
        k: int
    ) -> list[MinimalSource]:
        if not isinstance(query, str) or not len(query.strip()):
            raise ValueError("error query must be str and not empty")
        elif not isinstance(k, int) or k <= 0:
            raise ValueError("error k must be int and > 0")
        query_ids = semantic_encode(query, self.model)
        scores = self.embeddings @ query_ids
        k_indices = np.argsort(scores)[::-1][:k]
        top_chunks = []
        for index in k_indices:
            top_chunks.append(self.corpus[int(index)])
        result = results_manger(top_chunks)
        # print(result[0].file_path)
        # print(result[0].first_character_index)
        # print(result[0].last_character_index)
        # print(len(result))
        return result


def semantic_dataset_search(
    dataset_path: str,
    k: int,
    save_directory: str
) -> None:
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must not be <= 0")
    query_data = RagDataset.model_validate(
        read_json_file(dataset_path)
    )
    ritriever = SemanticRetriever()
    data = query_data.rag_questions
    minimal_Search_results_data: list[MinimalSearchResults] = []
    for query in data:
        question_id = query.question_id
        question = query.question
        sources = ritriever.semantic_search(question, k)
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


def semantic_encode(
    data: str | list[str],
    model: SentenceTransformer
) -> np.ndarray:
    embeddings = model.encode(
        data,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )
    return embeddings


def semantic_embedding() -> None:
    retriver = bm25s.BM25.load("data/processed/index", load_corpus=True)
    texts: list[str] = []
    for chunk in retriver.corpus:
        texts.append(chunk["text"])
    model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2",
            device="cpu"
    )
    embeddings = semantic_encode(texts, model)
    output_dir = Path("data/processed/semantic")
    output_dir.mkdir(parents=True, exist_ok=True)

    if embeddings.shape != (len(texts), 384):
        raise ValueError("incomplete embedding index")

    np.save(output_dir / "embeddings.npy", embeddings)

    hashed = corpus_fingerprint(retriver.corpus)
    (output_dir / "corpus.sha256").write_text(
        hashed,
        encoding="utf-8"
    )


# def semantic_search(query, k):
#     embeddings = np.load("data/processed/semantic/embeddings.npy")
#     retriver = bm25s.BM25.load("data/processed/index", load_corpus=True)
#     corpus = retriver.corpus
#     if not isinstance(query, str) and not len(query.strip()):
#         raise ValueError("error query must be str and not empty")
#     elif not isinstance(k, int) or k <= 0:
#         raise ValueError("error k must be int and > 0")
#     if len(corpus) != len(embeddings):
#         raise ValueError("error len(corpus) != len(embeddings)")
#     model = SentenceTransformer(
#             "sentence-transformers/all-MiniLM-L6-v2",
#             device="cpu"
#     )
#     query_ids = semantic_encode(query, model)
#     scores = embeddings @ query_ids
#     k_indices = np.argsort(scores)[::-1][:k]
#     top_chunks = []
#     for index in k_indices:
#         top_chunks.append(corpus[int(index)])
#     result = results_manger(top_chunks)
#     print(result[0].file_path)
#     print(result[0].first_character_index)
#     print(result[0].last_character_index)
#     print(len(result))
#     return result
    


# semantic_embedding()

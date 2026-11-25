from src.models import RagDataset, StudentSearchResults
from src.utils import read_json_file

ground_truth = RagDataset.model_validate(
    read_json_file(
        "data/datasets/AnsweredQuestions/dataset_docs_public.json"
    )
)

bm25 = StudentSearchResults.model_validate(
    read_json_file(
        "data/output/search_results/UnansweredQuestions/dataset_docs_public.json"
    )
)

semantic = StudentSearchResults.model_validate(
    read_json_file(
        "data/output/semantic_top20/dataset_docs_public.json"
    )
)

bm25_by_id = {
    item.question_id: item
    for item in bm25.search_results
}

semantic_by_id = {
    item.question_id: item
    for item in semantic.search_results
}

question_id = ground_truth.rag_questions[0].question_id

bm25_result = bm25_by_id[question_id]
semantic_result = semantic_by_id[question_id]

print(len(ground_truth.rag_questions))
print(len(bm25_by_id))
print(len(semantic_by_id))

from src.models import AnsweredQuestion
from src.evaluator import calculate_recall

counts = {
    "both": 0,
    "bm25_only": 0,
    "semantic_only": 0,
    "neither": 0,
}

for question in ground_truth.rag_questions:
    if not isinstance(question, AnsweredQuestion):
        raise ValueError("Ground truth question has no correct sources")

    question_id = question.question_id
    correct_sources = question.sources

    bm25_result = bm25_by_id[question_id]
    semantic_result = semantic_by_id[question_id]

    bm25_score = calculate_recall(
        correct_sources,
        bm25_result.retrieved_sources,
        5,
    )

    semantic_score = calculate_recall(
        correct_sources,
        semantic_result.retrieved_sources,
        20,
    )

    bm25_found = bm25_score > 0
    semantic_found = semantic_score > 0

    if bm25_found and semantic_found:
        counts["both"] += 1

    elif bm25_found:
        counts["bm25_only"] += 1

    elif semantic_found:
        counts["semantic_only"] += 1

    else:
        counts["neither"] += 1

print("\n=== Complementary Retrieval Analysis ===")

for category, count in counts.items():
    print(f"{category}: {count}")

assert sum(counts.values()) == len(ground_truth.rag_questions)
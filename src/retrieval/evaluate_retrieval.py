import json
from pathlib import Path
from urllib.parse import urlparse

import chromadb
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[2]

QUESTIONS_FILE = ROOT / "data" / "evaluation" / "retrieval_questions.json"
DB_PATH = ROOT / "vector_store"

# COLLECTION_NAME = "arabic_medical_articles"
# MODEL_NAME = "intfloat/multilingual-e5-small"

COLLECTION_NAME = "arabic_medical_bge_m3"
MODEL_NAME = "BAAI/bge-m3"

TOP_K = 5


def load_questions():
    with open(QUESTIONS_FILE, encoding="utf-8") as file:
        return json.load(file)


def get_article_slug(url):
    return urlparse(url).path.rstrip("/").split("/")[-1]


def main():

    model = SentenceTransformer(MODEL_NAME)

    client = chromadb.PersistentClient(path=str(DB_PATH))
    collection = client.get_collection(COLLECTION_NAME)

    questions = load_questions()

    recalls = []
    reciprocal_ranks = []
    precisions = []

    for item in questions:

        question = item["question"]
        expected_article = item["expected_article"]

        query_embedding = model.encode(
            question,
            normalize_embeddings=True
        )

        results = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(TOP_K, collection.count()),
            include=["metadatas", "distances"]
        )

        metadatas = results["metadatas"][0]

        retrieved_articles = [
            get_article_slug(m["source_url"])
            for m in metadatas
        ]

        relevant_ranks = [
            rank
            for rank, article in enumerate(retrieved_articles, 1)
            if article == expected_article
        ]

        recall = float(bool(relevant_ranks))

        reciprocal_rank = (
            1 / relevant_ranks[0] if relevant_ranks else 0
        )

        precision = (
            sum(a == expected_article for a in retrieved_articles)
            / len(retrieved_articles)
            if retrieved_articles else 0
        )

        recalls.append(recall)
        reciprocal_ranks.append(reciprocal_rank)
        precisions.append(precision)

        print(f"\nQuestion: {question}")
        print(f"Expected: {expected_article}")
        print("Retrieved:", retrieved_articles)
        print(f"Recall@{TOP_K}: {recall:.2f}")
        print(f"MRR contribution: {reciprocal_rank:.2f}")
        print(f"Precision@{TOP_K}: {precision:.2f}")

    total = len(questions)

    if not total:
        print("No questions found!")
        return

    print("\n========== FINAL METRICS ==========")
    print(f"Questions: {total}")
    print(f"Recall@{TOP_K}: {sum(recalls) / total:.4f}")
    print(f"MRR@{TOP_K}: {sum(reciprocal_ranks) / total:.4f}")
    print(f"Precision@{TOP_K}: {sum(precisions) / total:.4f}")


if __name__ == "__main__":
    main()

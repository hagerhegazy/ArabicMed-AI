from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[2]

DB_PATH = ROOT / "vector_store"

MODEL_NAME = "intfloat/multilingual-e5-small"

COLLECTION_NAME = "arabic_medical_articles"


def main():

    model = SentenceTransformer(MODEL_NAME)

    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    question = "ما أسباب الإصابة بالسمنة؟"

    query_embedding = model.encode(
        "query: " + question,
        normalize_embeddings=True
    )

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=5,
        include=["documents", "metadatas", "distances"]
    )

    print("\nQuestion:", question)

    print("\n========== SEARCH RESULTS ==========")

    for i in range(len(results["documents"][0])):

        metadata = results["metadatas"][0][i]

        print(f"\nResult {i + 1}")

        print("Title:", metadata["title"])
        print("Section:", metadata["section"])
        print("Distance:", results["distances"][0][i])
        print("Source:", metadata["source_url"])

        print("\nText:")
        print(results["documents"][0][i])

        print("-" * 60)


if __name__ == "__main__":
    main()

# from pathlib import Path

# Path("result.txt").write_text("اهلا وسهلا\n", encoding="utf-8")
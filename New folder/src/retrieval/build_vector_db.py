import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# Project paths
ROOT = Path(__file__).resolve().parents[2]

CHUNKS_FILE = ROOT / "data" / "processed" / "chunks.jsonl"
DB_PATH = ROOT / "vector_store"

COLLECTION_NAME = "arabic_medical_articles"

MODEL_NAME = "intfloat/multilingual-e5-small"

BATCH_SIZE = 64


def load_chunks():

    chunks = []

    with open(CHUNKS_FILE, encoding="utf-8") as file:

        for line in file:

            if line.strip():
                chunks.append(json.loads(line))

    return chunks


def main():

    print("Loading chunks...")

    chunks = load_chunks()

    print(f"Loaded {len(chunks)} chunks")

    if not chunks:
        raise ValueError("No chunks found!")

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded!")

    print("\nConnecting to ChromaDB...")

    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    print("Collection ready!")

    # Process chunks in batches
    for start in range(0, len(chunks), BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]

        documents = [
            "passage: " + item["text"]
            for item in batch
        ]

        embeddings = model.encode(
            documents,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        ids = [
            item["chunk_id"]
            for item in batch
        ]

        texts = [
            item["text"]
            for item in batch
        ]

        metadatas = []

        for item in batch:

            metadatas.append({
                "article_id": str(item["article_id"]),
                "chunk_index": int(item["chunk_index"]),
                "title": str(item["title"]),
                "section": str(item.get("section", "")),
                "source": str(item["source"]),
                "source_url": str(item["source_url"]),
                "language": str(item["language"])
            })

        collection.upsert(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas
        )

        print(
            f"Stored {min(start + BATCH_SIZE, len(chunks))}"
            f"/{len(chunks)} chunks"
        )

    print("\n========== VECTOR DATABASE REPORT ==========")

    print("Collection:", collection.name)
    print("Total stored chunks:", collection.count())
    print("Database location:", DB_PATH)


if __name__ == "__main__":
    main()

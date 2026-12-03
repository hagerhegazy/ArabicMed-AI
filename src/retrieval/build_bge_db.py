import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[2]

CHUNKS_FILE = ROOT / "data" / "processed" / "chunks.jsonl"
DB_PATH = ROOT / "vector_store"

MODEL_NAME = "BAAI/bge-m3"
COLLECTION_NAME = "arabic_medical_bge_m3"

BATCH_SIZE = 32


def main():

    with open(CHUNKS_FILE, encoding="utf-8") as file:
        chunks = [json.loads(line) for line in file if line.strip()]

    print("Chunks loaded:", len(chunks))

    model = SentenceTransformer(MODEL_NAME)

    client = chromadb.PersistentClient(path=str(DB_PATH))

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    for start in range(0, len(chunks), BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]

        texts = [item["text"] for item in batch]

        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        collection.upsert(
            ids=[item["chunk_id"] for item in batch],
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=[
                {
                    "article_id": str(item["article_id"]),
                    "chunk_index": int(item["chunk_index"]),
                    "title": str(item["title"]),
                    "section": str(item.get("section", "")),
                    "source": str(item["source"]),
                    "source_url": str(item["source_url"]),
                    "language": str(item["language"])
                }
                for item in batch
            ]
        )

        print(f"Stored {min(start + BATCH_SIZE, len(chunks))}/{len(chunks)}")

    print("\nBGE-M3 collection created!")
    print("Total:", collection.count())


if __name__ == "__main__":
    main()

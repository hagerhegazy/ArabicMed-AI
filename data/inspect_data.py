# import json
# from pathlib import Path

# path = Path("data/processed/chunks.jsonl")

# chunks = []

# with open(path, encoding="utf-8") as file:
#     for line in file:
#         if line.strip():
#             chunks.append(json.loads(line))

# print("Total chunks:", len(chunks))

# if chunks:
#     print("\nFirst chunk:")
#     print("Title:", chunks[0]["title"])
#     print("Chunk ID:", chunks[0]["chunk_id"])
#     print("Source:", chunks[0]["source_url"])
#     print("Text length:", len(chunks[0]["text"]))
#     print("\nText:")
#     print(chunks[0]["text"])

#     print("\nChunk length statistics:")
#     lengths = [len(c["text"]) for c in chunks]

#     print("Minimum:", min(lengths))
#     print("Maximum:", max(lengths))
#     print("Average:", sum(lengths) / len(lengths))


import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

models = client.models.list()
for model in models.data:
  print(model.id)
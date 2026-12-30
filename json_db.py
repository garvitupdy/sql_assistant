import json
import chromadb
from sentence_transformers import SentenceTransformer

# 1. Load your prepared JSONL records
records = []
with open("concepts_ready.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        records.append(json.loads(line))

# Separate into parallel lists for ChromaDB
ids = [rec["id"] for rec in records]
documents = [rec["text"] for rec in records]
metadatas = [rec["metadata"] for rec in records]

# 2. Generate embeddings using your Hugging Face model
model_name = "BAAI/bge-base-en-v1.5"  # Swap with your chosen HF model
model = SentenceTransformer(model_name)
embeddings = model.encode(documents, batch_size=64, normalize_embeddings=True).tolist()

# 3. Initialize a persistent local ChromaDB client
client = chromadb.PersistentClient(path="./chroma_db")

# Create or load a collection (using cosine similarity to match normalized embeddings)
collection = client.get_or_create_collection(
    name="sql_interview_concepts",
    metadata={"hnsw:space": "cosine"}
)

# 4. Upsert all 51 records in one batch
collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=embeddings,
    metadatas=metadatas
)

print(f"Successfully stored {collection.count()} records in ChromaDB!")

# 5. Example: How to query ChromaDB later
query_text = "Why is a leading wildcard bad in SQL?"
query_vector = model.encode([query_text], normalize_embeddings=True).tolist()

results = collection.query(
    query_embeddings=query_vector,
    n_results=2,
    # Optional: filter by exact metadata before searching
    # where={"category": "Under the Hood Mechanics"}
)

print("\nTop Match Document:\n", results["documents"][0][0])
print("\nTop Match Metadata:\n", results["metadatas"][0][0])

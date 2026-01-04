from sentence_transformers import SentenceTransformer
import chromadb
from transformers import pipeline


documents = [
    "Neural networks learn patterns from data using gradient descent.",
    "Transformers use self-attention to model long-range dependencies.",
    "Large Language Models can hallucinate when not grounded.",
]

def chunk_text(text, chunk_size=40, overlap=10):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap
    return chunks
def retrieve(query, k=3):
    q_vec = embedder.encode([query], normalize_embeddings=True)[0]
    results = collection.query(
        query_embeddings=[q_vec.tolist()],
        n_results=k
    )
    return results["documents"][0]

def generate_answer(prompt):
    output = llm(prompt)
    return output[0]["generated_text"]




chunks = []
for d in documents:
    chunks.extend(chunk_text(d))

print(f"Chunks: {len(chunks)}")


embedder = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = embedder.encode(chunks, normalize_embeddings=True)

client = chromadb.Client()
collection = client.get_or_create_collection("rag_docs")

collection.add(
    documents=chunks,
    embeddings=embeddings.tolist(),
    ids=[f"c{i}" for i in range(len(chunks))]
)



question = "How does RAG reduce hallucinations?"
context_chunks = retrieve(question, k=3)

print("\nRetrieved context:")
for c in context_chunks:
    print("-", c)

prompt = f"""
You are a factual assistant.
Answer ONLY using the context below.
If the answer is not present, say "I don't know".

Context:
{chr(10).join(context_chunks)}

Question:
{question}
"""

llm = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    max_length=256
)

answer = generate_answer(prompt)
print("Answer:\n", answer)

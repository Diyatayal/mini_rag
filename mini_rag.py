import os, sqlite3, pickle
import fitz  
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from rank_bm25 import BM25Okapi
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import google.generativeai as genai

genai.configure(api_key="AIzaSyBZ1f6Eh0NDcg0Zd0dclJ2iyE8P3XMYsHY")  # <- replace with os.getenv for safety
gemini_model = genai.GenerativeModel("gemini-1.5-flash")


# -----------------------------
# Helper: Chunk Text
# -----------------------------
def chunk_text(text, chunk_size=200, overlap=50):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if len(chunk.strip()) > 50:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def ingest_pdfs(pdf_dir="data", db_path="chunks.db"):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY,
            doc_id TEXT,
            text TEXT,
            page INT
        )
    """)

    total_chunks = 0
    for fname in os.listdir(pdf_dir):
        if not fname.endswith(".pdf") or fname.startswith("._"):
            continue

        pdf_path = os.path.join(pdf_dir, fname)
        try:
            pdf = fitz.open(pdf_path)
        except Exception as e:
            print(f"Skipping {fname}: {e}")
            continue

        for page_no, page in enumerate(pdf):
            text = page.get_text("text")
            if not text.strip():
                continue
            for chunk in chunk_text(text, chunk_size=200, overlap=50):
                cur.execute("INSERT INTO chunks (doc_id, text, page) VALUES (?,?,?)",
                            (fname, chunk, page_no))
                total_chunks += 1

    conn.commit()
    conn.close()
    print(f"Ingested {total_chunks} chunks into {db_path}")


def debug_db(db_path="chunks.db"):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM chunks")
    print("Total chunks in DB:", cur.fetchone()[0])
    conn.close()


# -----------------------------
# Build FAISS Index
# -----------------------------
def build_index(db_path="chunks.db", index_path="faiss.index", id_map_path="id_map.pkl"):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    rows = cur.execute("SELECT id, text FROM chunks").fetchall()
    conn.close()

    if not rows:
        raise RuntimeError("No chunks found in DB. Run ingest_pdfs() first.")

    ids, texts = zip(*rows)
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embedder.encode(list(texts), show_progress_bar=True, normalize_embeddings=True)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(np.array(embeddings, dtype=np.float32))
    faiss.write_index(index, index_path)

    id_map = dict(zip(range(len(ids)), ids))
    with open(id_map_path, "wb") as f:
        pickle.dump(id_map, f)

    return embedder, index, id_map


# -----------------------------
# Search (Baseline + Reranker)
# -----------------------------
def baseline_search(query, embedder, index, id_map, db_path="chunks.db", k=5):
    q_emb = embedder.encode([query], normalize_embeddings=True)
    D, I = index.search(np.array(q_emb, dtype=np.float32), k)

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    results = []
    for score, idx in zip(D[0], I[0]):
        chunk_id = id_map[idx]
        row = cur.execute("SELECT doc_id, text, page FROM chunks WHERE id=?", (chunk_id,)).fetchone()
        results.append({"text": row[1], "doc_id": row[0], "page": row[2], "score": float(score)})
    conn.close()
    return results


def rerank_search(query, embedder, index, id_map, db_path="chunks.db", k=5, alpha=0.7):
    baseline = baseline_search(query, embedder, index, id_map, db_path, k * 2)

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    texts = [row[0] for row in cur.execute("SELECT text FROM chunks").fetchall()]
    conn.close()

    tokenized = [t.lower().split() for t in texts]
    bm25 = BM25Okapi(tokenized)
    bm25_scores = bm25.get_scores(query.lower().split())

    for i, r in enumerate(baseline):
        bm25_score = bm25_scores[i] if bm25_scores is not None else 0
        r["hybrid_score"] = alpha * r["score"] + (1 - alpha) * bm25_score

    return sorted(baseline, key=lambda x: x["hybrid_score"], reverse=True)[:k]


def build_answer(results, threshold=0.3):
    if not results or results[0]["score"] < threshold:
        return None
    top = results[0]
    return {
        "answer": top["text"][:300],
        "citation": f"{top['doc_id']} (page {top['page']})"
    }


# -----------------------------
# Refine Answer with Gemini
# -----------------------------
def refine_answer_with_gemini(query, contexts, top_k=3):
    top_contexts = contexts[:top_k]
    context_text = "\n\n".join([f"[{c['doc_id']} - page {c['page']}]: {c['text']}" for c in top_contexts])

    prompt = f"""
You are an expert assistant.
Question: {query}
Contexts: {context_text}
Using only the provided context, generate a clear, concise, and structured answer.
If unsure, say you cannot answer.
"""
    response = gemini_model.generate_content(
        prompt,
        generation_config={"temperature": 0}
    )
    return response.text


# -----------------------------
# FastAPI
# -----------------------------
app = FastAPI()

class AskRequest(BaseModel):
    q: str
    k: int = 5
    mode: str = "baseline"

@app.post("/ask")
def ask(req: AskRequest):
    # Baseline search
    baseline_results = baseline_search(req.q, embedder, index, id_map, k=req.k)
    baseline_answer = build_answer(baseline_results)
    baseline_refined = refine_answer_with_gemini(req.q, baseline_results, top_k=3) if baseline_answer else "No confident answer."

    # Reranker search
    rerank_results = rerank_search(req.q, embedder, index, id_map, k=req.k)
    rerank_answer = build_answer(rerank_results)
    rerank_refined = refine_answer_with_gemini(req.q, rerank_results, top_k=3) if rerank_answer else "No confident answer."

    return {
        "question": req.q,
        "baseline_answer": baseline_refined,
        "rerank_answer": rerank_refined,
        "baseline_contexts": baseline_results,
        "rerank_contexts": rerank_results
    }



# -----------------------------
# Main driver
# -----------------------------
if __name__ == "__main__":
    if not os.path.exists("chunks.db"):
        ingest_pdfs()
    debug_db()

    id_map_path = "id_map.pkl"
    if not os.path.exists("faiss.index"):
        embedder, index, id_map = build_index(index_path="faiss.index", id_map_path=id_map_path)
    else:
        embedder = SentenceTransformer("all-MiniLM-L6-v2")
        index = faiss.read_index("faiss.index")
        with open(id_map_path, "rb") as f:
            id_map = pickle.load(f)

    # -----------------------------
    # Run RIA Test Questions at startup
    # -----------------------------
    test_questions = [
        "What is the role of RIA in developing robot standards and how does it participate in ANSI and ISO committees?",
        "Explain the history of RIA and its foundational standard.",
        "List the key definitions provided by RIA for robots, automated robots, and poses.",
        "What are the main RIA standards currently in use for industrial robots?",
        "Describe the process of RIA standards development and adoption.",
        "Compare ANSI R15.06-2012 and ISO 10218-1,2:2011 standards.",
        "Provide examples of RIA resources for safety and standards.",
        "Summarize the benefits of following RIA robot standards."
    ]

    print("\n=== Running Test Questions (Baseline vs Reranker) ===")
for q in test_questions:
    # Baseline search
    baseline_results = baseline_search(q, embedder, index, id_map, k=5)
    baseline_answer = build_answer(baseline_results)
    baseline_refined = refine_answer_with_gemini(q, baseline_results, top_k=3) if baseline_answer else "No confident answer."

    # Reranker search
    rerank_results = rerank_search(q, embedder, index, id_map, k=5)
    rerank_answer = build_answer(rerank_results)
    rerank_refined = refine_answer_with_gemini(q, rerank_results, top_k=3) if rerank_answer else "No confident answer."

    # Print comparison
    print(f"\nQ: {q}")
    print(f"Baseline Answer: {baseline_refined}")
    print(f"Reranker Answer: {rerank_refined}")

    # -----------------------------
    # Start FastAPI server
    # -----------------------------
    uvicorn.run(app, host="0.0.0.0", port=8000)

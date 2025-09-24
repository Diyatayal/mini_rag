import os, sqlite3, json
import fitz  # PyMuPDF for PDF reading
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from rank_bm25 import BM25Okapi
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import google.generativeai as genai

# Configure with your API key
genai.configure(api_key="AIzaSyApLPsrznTDCrfn0f56rAHzTxYKSmRyWIk")

model = genai.GenerativeModel("gemini-1.5-flash")

def chunk_text(text, chunk_size=200, overlap=50):
    """
    Splits text into overlapping chunks of roughly `chunk_size` words.
    Each new chunk starts `chunk_size - overlap` words after the previous.
    """
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if len(chunk.strip()) > 50:  # filter out very tiny chunks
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
            print(f"❌ Skipping {fname}: {e}")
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
    print(f"✅ Ingested {total_chunks} chunks into {db_path}")



def debug_db(db_path="chunks.db"):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM chunks")
    print("Total chunks in DB:", cur.fetchone()[0])
    conn.close()



def build_index(db_path="chunks.db", index_path="faiss.index"):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    rows = cur.execute("SELECT id, text FROM chunks").fetchall()
    conn.close()

    if not rows:
        raise RuntimeError("❌ No chunks found in DB. Run ingest_pdfs() first.")

    ids, texts = zip(*rows)
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(list(texts), show_progress_bar=True, normalize_embeddings=True)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(np.array(embeddings, dtype=np.float32))
    faiss.write_index(index, index_path)

    return model, index, dict(zip(range(len(ids)), ids))



def baseline_search(query, model, index, id_map, db_path="chunks.db", k=5):
    q_emb = model.encode([query], normalize_embeddings=True)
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


def rerank_search(query, model, index, id_map, db_path="chunks.db", k=5, alpha=0.7):
    # baseline
    baseline = baseline_search(query, model, index, id_map, db_path, k * 2)

    # bm25
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    texts = [row[0] for row in cur.execute("SELECT text FROM chunks").fetchall()]
    conn.close()

    tokenized = [t.lower().split() for t in texts]
    bm25 = BM25Okapi(tokenized)
    bm25_scores = bm25.get_scores(query.lower().split())

    # hybrid score
    for r in baseline:
        bm25_score = bm25_scores[r["doc_id"]] if isinstance(r["doc_id"], int) else 0
        r["hybrid_score"] = alpha * r["score"] + (1 - alpha) * bm25_score

    return sorted(baseline, key=lambda x: x["hybrid_score"], reverse=True)[:k]


def build_answer(results, threshold=0.3):
    if not results or results[0]["score"] < threshold:
        return None
    top = results[0]
    answer = top["text"][:300]  # crude extractive snippet
    citation = f"{top['doc_id']} (page {top['page']})"
    return {"answer": answer, "citation": citation}




app = FastAPI()

class AskRequest(BaseModel):
    q: str
    k: int = 5
    mode: str = "baseline"

@app.post("/ask")
def ask(req: AskRequest):
    if req.mode == "baseline":
        results = baseline_search(req.q, model, index, id_map, k=req.k)
    else:
        results = rerank_search(req.q, model, index, id_map, k=req.k)
    answer = build_answer(results)
    return {"answer": answer, "contexts": results, "reranker_used": req.mode}


if __name__ == "__main__":
    ingest_pdfs()
    debug_db()
    if not os.path.exists("chunks.db"):
        ingest_pdfs()
    if not os.path.exists("faiss.index"):
        model, index, id_map = build_index()
    else:
        model = SentenceTransformer("all-MiniLM-L6-v2")
        index = faiss.read_index("faiss.index")
        # load id_map from saved pickle/json
    uvicorn.run(app, host="0.0.0.0", port=8000)

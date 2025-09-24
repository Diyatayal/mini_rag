# 📘 Mini RAG with Gemini Re-Ranker

This project implements a **Retrieval-Augmented Generation (RAG)** pipeline using:

- **PDF ingestion & chunking** (with overlap for context preservation)  
- **FAISS vector search** (baseline semantic search)  
- **Hybrid reranker (FAISS + BM25)** for better retrieval quality  
- **Gemini 1.5 Flash** for refining answers with context  
- **FastAPI** for serving an `/ask` endpoint  

---

## 🚀 Features
- Ingests PDFs into an SQLite database with chunked text  
- Builds a FAISS index using `SentenceTransformers`  
- Supports:
  - **Baseline Search** (vector search only)  
  - **Hybrid Reranker** (semantic + BM25 scoring)  
- Refines answers using **Gemini 1.5 Flash**  
- Provides a FastAPI endpoint `/ask` for querying  

---

## 📂 Project Structure
mini_rag/
│── data/ # PDF files go here
│── chunks.db # SQLite DB of text chunks
│── faiss.index # FAISS index (auto-generated)
│── id_map.pkl # ID mapping for FAISS chunks
│── mini_rag.py # Main script (server + pipeline)
│── requirements.txt # Python dependencies
│── README.md # Project documentation




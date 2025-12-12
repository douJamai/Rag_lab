# 🧠 Retrieval-Augmented Generation (RAG) Mini Project

This project demonstrates how to build a simple **Retrieval-Augmented Generation (RAG)** system using Python.  
It loads a set of documents, embeds them into a vector store, retrieves relevant chunks based on a query, and generates an answer using a language model.

This repository includes:

- Document ingestion & chunking  
- Vector store creation (FAISS or similar)  
- Retrieval pipeline  
- RAG answer generation  
- Two versions of the pipeline (`rag.py` and `rag_2.py`) for experimentation  

---

## 📂 Project Structure

project/
│
├── documents/ # Source PDFs / text files to index
│
├── vectorstore/ # Saved FAISS index + embeddings (ignored by Git)
│
├── rag.py # First RAG implementation
├── rag_2.py # Improved or alternative version
│
├── requirements.txt # Project dependencies
│
└── README.md # Project documentation
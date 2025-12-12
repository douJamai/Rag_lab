import os
import pickle
import requests
import numpy as np
from pypdf import PdfReader
import faiss
import sentence_transformers
import streamlit as st

# ---------------------------------------------------------
# 1) CONFIG
# ---------------------------------------------------------
PDF_PATH = os.path.join("documents", "NaturalLanguageProcessingNLPforDocument.pdf")
VECTORSTORE_DIR = "vectorstore"
INDEX_PATH = os.path.join(VECTORSTORE_DIR, "faiss_index.bin")
CHUNKS_PATH = os.path.join(VECTORSTORE_DIR, "chunks.pkl")

OLLAMA_MODEL = "llama3.2:1b"   # ✅ modèle le plus léger
OLLAMA_URL = "http://localhost:11434/api/generate"

os.makedirs(VECTORSTORE_DIR, exist_ok=True)


# ---------------------------------------------------------
# 2) FUNCTIONS: LOAD PDF + CHUNKS
# ---------------------------------------------------------
def load_pdf(path: str) -> str:
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


# ---------------------------------------------------------
# 3) LOAD EMBEDDER (cached)
# ---------------------------------------------------------
@st.cache_resource
def get_embedder():
    return sentence_transformers.SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


# ---------------------------------------------------------
# 4) BUILD OR LOAD VECTORSTORE
# ---------------------------------------------------------
@st.cache_resource
def build_or_load_vectorstore():
    embedder = get_embedder()

    if os.path.exists(INDEX_PATH) and os.path.exists(CHUNKS_PATH):
        index = faiss.read_index(INDEX_PATH)
        with open(CHUNKS_PATH, "rb") as f:
            chunks = pickle.load(f)
        return index, chunks

    text = load_pdf(PDF_PATH)
    chunks = chunk_text(text)

    embeddings = embedder.encode(
        chunks, convert_to_numpy=True, normalize_embeddings=True
    )

    d = embeddings.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(embeddings)

    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)

    return index, chunks


# ---------------------------------------------------------
# 5) RETRIEVAL + OLLAMA LLM
# ---------------------------------------------------------
def retrieve_context(query, index, chunks, k=5):
    embedder = get_embedder()
    query_emb = embedder.encode([query], convert_to_numpy=True)
    distances, ids = index.search(query_emb, k)
    retrieved = [chunks[i] for i in ids[0]]
    return retrieved


def call_ollama(prompt):
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "temperature": 0.1,
    }
    response = requests.post(OLLAMA_URL, json=payload)

    if response.status_code != 200:
        return f"[ERREUR OLLAMA {response.status_code}] {response.text}"

    # Ollama renvoie object streamé → récupérer 'response'
    out = response.json().get("response", "")
    return out


def answer_question(question, index, chunks, k=5):
    retrieved = retrieve_context(question, index, chunks, k)

    context = "\n\n".join(retrieved)[:1500]

    prompt = f"""
Tu es un assistant intelligent.

Répond STRICTEMENT en utilisant uniquement le CONTEXTE ci-dessous.
Si la réponse n'est pas dans le CONTEXTE, réponds exactement :
"Je ne sais pas en me basant sur le document."

CONTEXTE:
{context}

QUESTION:
{question}

RÉPONSE:

    return call_ollama(prompt)
"""

# ---------------------------------------------------------
# 6) STREAMLIT UI
# ---------------------------------------------------------
def main():
    st.title("📘 RAG Demo (Ollama + Llama3.2:1B)")
    st.write("Pose une question sur le PDF analysé localement.")

    with st.spinner("Chargement de la base vectorielle..."):
        index, chunks = build_or_load_vectorstore()

    st.success(f"{len(chunks)} chunks indexés ✔")

    question = st.text_input("💬 Entrez votre question :")
    k = st.slider("Nombre de chunks à récupérer :", 1, 10, 5)

    if question:
        with st.spinner("Génération de la réponse..."):
            answer, context, retrieved = answer_question(question, index, chunks, k)

        st.subheader("🧠 Réponse:")
        st.write(answer)

        with st.expander("📄 Contexte utilisé:"):
            st.write(context)

        with st.expander("🔍 Chunks récupérés:"):
            for i, ch in enumerate(retrieved):
                st.markdown(f"*Chunk {i}*")
                st.write(ch)
                st.markdown("---")


if _name_ == "_main_":
    main()

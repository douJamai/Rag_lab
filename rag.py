import os
import pickle
import requests
import numpy as np
import pypdf
import faiss
from sentence_transformers import SentenceTransformer
import streamlit as st

# ---------------------------------------------------------
# 1) CONFIG
# ---------------------------------------------------------
PDF_PATH = os.path.join("documents", "NaturalLanguageProcessingNLPforDocument.pdf")
VECTORSTORE_DIR = "vectorstore"
INDEX_PATH = os.path.join(VECTORSTORE_DIR, "faiss_index.bin")
CHUNKS_PATH = os.path.join(VECTORSTORE_DIR, "chunks.pkl")

OLLAMA_MODEL = "llama3.2:1b"          # ✅ modèle léger
OLLAMA_URL = "http://localhost:11434/api/chat"   # ✅ endpoint chat (JSON unique)

os.makedirs(VECTORSTORE_DIR, exist_ok=True)


# ---------------------------------------------------------
# 2) FUNCTIONS: LOAD PDF + CHUNKS
# ---------------------------------------------------------
def load_pdf(path: str) -> str:
    reader = pypdf.PdfReader(path)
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
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


# ---------------------------------------------------------
# 4) BUILD OR LOAD VECTORSTORE
# ---------------------------------------------------------
@st.cache_resource
def get_index_and_chunks():
    embedder = get_embedder()

    if os.path.exists(INDEX_PATH) and os.path.exists(CHUNKS_PATH):
        index = faiss.read_index(INDEX_PATH)
        with open(CHUNKS_PATH, "rb") as f:
            chunks = pickle.load(f)
        return index, chunks

    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"PDF non trouvé : {PDF_PATH}")

    text = load_pdf(PDF_PATH)
    chunks = chunk_text(text)

    embeddings = embedder.encode(
        chunks, convert_to_numpy=True, normalize_embeddings=True
    )

    d = embeddings.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(embeddings)

    faiss.write_index(index, INDEX_PATH)
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)

    return index, chunks


# ---------------------------------------------------------
# 5) RETRIEVAL
# ---------------------------------------------------------
def retrieve_context(query, index, chunks, k=5):
    embedder = get_embedder()
    query_emb = embedder.encode([query], normalize_embeddings=True)
    distances, ids = index.search(query_emb, k)
    retrieved = [chunks[i] for i in ids[0]]
    return retrieved


# ---------------------------------------------------------
# 6) APPEL À OLLAMA (CHAT)
# ---------------------------------------------------------
def call_ollama(system_prompt: str, user_prompt: str) -> str:
    """
    Appelle le modèle local via /api/chat (réponse JSON unique).
    """
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,   # une seule réponse, pas de streaming
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=120)
    except requests.exceptions.RequestException as e:
        return f"[ERREUR] Impossible de contacter Ollama : {e}"

    if response.status_code != 200:
        return f"[ERREUR OLLAMA {response.status_code}] {response.text}"

    data = response.json()
    # format: {"message": {"role": "...", "content": "..."}}
    message = data.get("message", {})
    content = message.get("content", "").strip()
    if not content:
        return "[ERREUR] Réponse vide du modèle."
    return content


# ---------------------------------------------------------
# 7) RAG : RETRIEVAL + LLM
# ---------------------------------------------------------
def answer_question(question, index, chunks, k=5):
    retrieved = retrieve_context(question, index, chunks, k)
    context = "\n\n".join(retrieved)[:2000]

    system_prompt = (
        "Tu es un assistant spécialisé en question-réponse basé sur des documents. "
        "Tu dois répondre UNIQUEMENT à partir du CONTEXTE fourni. "
        "Si la réponse n'est pas dans le contexte, tu dois répondre exactement : "
        "\"Je ne sais pas en me basant sur le document.\" "
        "Ne rajoute pas d'informations externes."
    )

    user_prompt = f"""
CONTEXTE :
{context}

QUESTION :
{question}

Réponds de manière claire et concise.
"""

    answer = call_ollama(system_prompt, user_prompt)
    return answer, context, retrieved


# ---------------------------------------------------------
# 8) STREAMLIT UI
# ---------------------------------------------------------
def main():
    st.title("📘 RAG Demo (Ollama + Llama3.2:1B)")
    st.write("Pose une question sur le PDF analysé localement.")

    with st.spinner("Chargement de la base vectorielle..."):
        try:
            index, chunks = get_index_and_chunks()
        except FileNotFoundError as e:
            st.error(str(e))
            st.stop()

    st.success(f"{len(chunks)} chunks indexés ✔️")

    question = st.text_input("💬 Entrez votre question :")
    k = st.slider("Nombre de chunks à récupérer :", 1, 10, 5)

    if question:
        with st.spinner("Génération de la réponse..."):
            answer, context, retrieved = answer_question(question, index, chunks, k)

        st.subheader("🧠 Réponse :")
        st.write(answer)

        with st.expander("📄 Contexte utilisé :"):
            st.write(context)

        with st.expander("🔍 Chunks récupérés :"):
            for i, ch in enumerate(retrieved):
                st.markdown(f"**Chunk {i}**")
                st.write(ch)
                st.markdown("---")


if __name__ == "__main__":
    main()
